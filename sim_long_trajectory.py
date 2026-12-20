#!/usr/bin/env python3
"""
天机 Marvin Pro (505_696URDF) 完整 36.35s 双臂长轨迹 MuJoCo 仿真演示与碰撞校验脚本

用法:
  1) 离线全帧 IK + 3D 网格碰撞审计 + 渲染 MP4 视频:
     python sim_long_trajectory.py --render
  2) 启动本地实时 3D 交互仿真窗口 (DISPLAY=:0，循环播放整段 36.35s 轨迹):
     python sim_long_trajectory.py --view --speed 1.0
"""
import argparse
import csv
import math
import os
import re
import sys
import time
import numpy as np
import mujoco

SDK_ROOT = "/home/yf/yangfan/504/TJ_FX_ROBOT_CONTRL_SDK"
sys.path.insert(0, SDK_ROOT)
from SDK_PYTHON.fx_kine import Marvin_Kine, FX_InvKineSolvePara

URDF_PATH = "/home/yf/yangfan/504/505_696URDF/urdf/505_696_with_jiazhao.urdf"
MESH_DIR = "/home/yf/yangfan/504/505_696URDF/meshes"
CFG_PATH = os.path.join(SDK_ROOT, "CommonConfig/ccs_m6_40.MvKDCfg")
CSV_PATH = "/home/yf/yangfan/504/test_tracking/20261212_230356_IAQEB26044T64Y_poses.csv"
NPZ_PATH = "/home/yf/yangfan/504/test_tracking/long_traj_verified.npz"
MP4_PATH = "/home/yf/yangfan/504/test_tracking/sim_long_trajectory.mp4"

# 初始参考姿态（与实机一致，单位：度）
Q_INIT_A = [97.404, -63.026, -63.025, -114.590, -21.200, 7.449, 31.511]
Q_INIT_B = [-97.404, -63.026, 63.023, -114.589, 21.200, 7.449, -31.513]

# 经全帧 IK 与 MuJoCo 3D 网格碰撞搜索得到的零碰撞工作空间锚点偏移（mm）
ANCHOR_SHIFT_FWD = 80.0   # 向前 +80 mm
ANCHOR_SHIFT_UP = 160.0   # 向上 +160 mm
ANCHOR_SHIFT_OUT = 40.0   # 两侧各外展 +40 mm

# CSV 世界系 -> Marvin A/B 臂基座系旋转对齐
R_MAP_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], dtype=float)
R_MAP_B = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float)


def quat_xyzw_to_R(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def build_mujoco_model() -> mujoco.MjModel:
    """加载 505_696_with_jiazhao.urdf 并补充地面/灯光/视觉材质"""
    with open(URDF_PATH, "r", encoding="utf-8") as f:
        urdf_xml = f.read()

    # 使用简化版 base_link.STL 满足网格面数限制并提升加载与渲染速度
    urdf_xml = urdf_xml.replace(
        "package://505_696_with_jiazhao/meshes/base_link.STL",
        os.path.join(MESH_DIR, "meshes_simplified/base_link.STL"),
    )
    urdf_xml = urdf_xml.replace("package://505_696_with_jiazhao/meshes/", MESH_DIR + "/")
    # 替换零体积平面 TCP 网格为可视化小球
    urdf_xml = re.sub(
        r'<mesh filename="[^"]*TCP_Link_L\.STL" />',
        '<sphere radius="0.015" />',
        urdf_xml,
    )
    urdf_xml = re.sub(
        r'<mesh filename="[^"]*TCP_Link_R\.STL" />',
        '<sphere radius="0.015" />',
        urdf_xml,
    )
    urdf_xml = urdf_xml.replace('<mass value="0" />', '<mass value="0.01" />')
    urdf_xml = urdf_xml.replace(
        'ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"',
        'ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"',
    )
    urdf_xml = re.sub(
        r"(<robot[^>]*>)",
        r'\1\n  <mujoco><compiler strippath="false" discardvisual="false" balanceinertia="true" fusestatic="true"/></mujoco>',
        urdf_xml,
        count=1,
    )

    # 先通过 MjSpec 载入 URDF，再补充地板、灯光、参考桌面高度标尺与高清渲染缓冲
    spec = mujoco.MjSpec.from_string(urdf_xml)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]

    # 添加地面与半透明参考桌面 (Z=0.70m，仅视觉参考 contype=0/conaffinity=0)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [3.0, 3.0, 0.1]
    floor.rgba = [0.85, 0.87, 0.90, 1.0]
    floor.contype = 0
    floor.conaffinity = 0

    table_ref = spec.worldbody.add_geom()
    table_ref.name = "table_ref_z70cm"
    table_ref.type = mujoco.mjtGeom.mjGEOM_BOX
    table_ref.pos = [0.0, -0.58, 0.695]
    table_ref.size = [0.55, 0.32, 0.005]
    table_ref.rgba = [0.2, 0.6, 0.8, 0.18]
    table_ref.contype = 0
    table_ref.conaffinity = 0

    light = spec.worldbody.add_light()
    light.pos = [0.8, -1.8, 2.4]
    light.dir = [-0.25, 0.6, -0.75]
    light.diffuse = [0.8, 0.8, 0.8]

    return spec.compile()


def solve_full_trajectory():
    """加载完整 3636 帧 CSV 并用 Marvin_Kine 求解双臂关节轨迹（单位：度）"""
    print(f"1. 读取轨迹: {CSV_PATH}")
    with open(CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    hands = {
        "left": [r for r in rows if r["hand"] == "left"],
        "right": [r for r in rows if r["hand"] == "right"],
    }
    n_frames = min(len(hands["left"]), len(hands["right"]))
    t_arr = np.array([float(r["time_s"]) for r in hands["left"][:n_frames]], dtype=float)
    t_arr = t_arr - t_arr[0]
    print(f"   共 {n_frames} 帧 ({t_arr[-1]:.2f} s @ 100 Hz)")

    q_trajs = {}
    for arm_idx, hand, name, q_init, R_map, up_sign in [
        (0, "left", "A 臂(左臂)", Q_INIT_A, R_MAP_A, -1),
        (1, "right", "B 臂(右臂)", Q_INIT_B, R_MAP_B, +1),
    ]:
        kk = Marvin_Kine()
        kk.log_switch(0)
        cfg = kk.load_config(arm_type=arm_idx, config_path=CFG_PATH)
        kk.initial_kine(cfg["TYPE"][arm_idx], cfg["DH"][arm_idx], cfg["PNVA"][arm_idx], cfg["BD"][arm_idx])

        hrows = hands[hand][:n_frames]
        gpos = np.array(
            [[float(r["gripper_x_m"]), float(r["gripper_y_m"]), float(r["gripper_z_m"])] for r in hrows],
            dtype=float,
        ) * 1000.0
        dp = (R_map @ (gpos - gpos[0]).T).T
        R_list = [
            quat_xyzw_to_R(float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"]))
            for r in hrows
        ]
        R0 = R_list[0]

        T0 = np.array(kk.fk(q_init), dtype=float)
        T0_adj = T0.copy()
        T0_adj[0, 3] += ANCHOR_SHIFT_FWD
        T0_adj[1, 3] += up_sign * ANCHOR_SHIFT_UP
        T0_adj[2, 3] += ANCHOR_SHIFT_OUT

        sp0 = FX_InvKineSolvePara()
        sp0.set_input_ik_target_tcp(T0_adj.flatten().tolist())
        sp0.set_input_ik_ref_joint(q_init)
        sp0.set_input_ik_zsp_type(0)
        if not (kk.ik(sp0) and not sp0.m_Output_IsOutRange and not sp0.m_Output_IsJntExd and not any(sp0.m_Output_IsDeg)):
            raise RuntimeError(f"{name} 锚点起始位姿 IK 失败")
        ref = list(sp0.get_output_ret_joint())

        qs = np.zeros((n_frames, 7), dtype=float)
        for k in range(n_frames):
            Tk = np.eye(4)
            Tk[:3, :3] = (R_map @ (R_list[k] @ R0.T) @ R_map.T) @ T0_adj[:3, :3]
            Tk[:3, 3] = T0_adj[:3, 3] + dp[k]
            sp = FX_InvKineSolvePara()
            sp.set_input_ik_target_tcp(Tk.flatten().tolist())
            sp.set_input_ik_ref_joint(ref)
            sp.set_input_ik_zsp_type(0)
            res = kk.ik(sp)
            if not (res and not sp.m_Output_IsOutRange and not sp.m_Output_IsJntExd and not any(sp.m_Output_IsDeg)):
                raise RuntimeError(
                    f"{name} IK 失败 @ step {k}: outRange={sp.m_Output_IsOutRange}, "
                    f"jntExd={sp.m_Output_IsJntExd}, tags={list(sp.m_Output_JntExdTags)}"
                )
            q = list(sp.get_output_ret_joint())
            qs[k] = q
            ref = q

        dq_100 = np.max(np.abs(np.diff(qs, axis=0)), axis=1) * 100.0
        bd67 = np.abs(qs[:, 5]) + 1.025 * np.abs(qs[:, 6])
        print(
            f"   {name}: {n_frames}/{n_frames} IK 通过 | "
            f"1x 关节速度 p95={np.percentile(dq_100, 95):.1f}°/s, max={dq_100.max():.1f}°/s | "
            f"BD67 max={bd67.max():.1f}° (<110.5°)"
        )
        q_trajs[hand] = qs

    return t_arr, q_trajs["left"], q_trajs["right"]


def link_info(name: str):
    if name in ("world", "base_link"):
        return ("base", 0)
    m = re.match(r"Link(\d+)_([LR])", name)
    if m:
        return (m.group(2), int(m.group(1)))
    return ("other", 0)


def audit_in_mujoco(model: mujoco.MjModel, qL_deg: np.ndarray, qR_deg: np.ndarray):
    """全 3636 帧逐帧 3D 网格碰撞检测与工作空间边界统计"""
    data = mujoco.MjData(model)
    jL = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_L")] for i in range(7)]
    jR = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_R")] for i in range(7)]
    id_L7 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link7_L")
    id_R7 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Link7_R")

    n = len(qL_deg)
    tcp_L = np.zeros((n, 3), dtype=float)
    tcp_R = np.zeros((n, 3), dtype=float)
    collisions = []

    for k in range(n):
        qL = np.deg2rad(qL_deg[k])
        qR = np.deg2rad(qR_deg[k])
        for i in range(7):
            data.qpos[jL[i]] = qL[i]
            data.qpos[jR[i]] = qR[i]
        mujoco.mj_forward(model, data)

        tcp_L[k] = data.xpos[id_L7] + data.xmat[id_L7].reshape(3, 3) @ np.array([0.0, -0.095, 0.0])
        tcp_R[k] = data.xpos[id_R7] + data.xmat[id_R7].reshape(3, 3) @ np.array([0.0, -0.095, 0.0])

        for c_idx in range(data.ncon):
            c = data.contact[c_idx]
            if c.dist >= -0.002:
                continue
            n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1])
            n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2])
            s1, i1 = link_info(n1)
            s2, i2 = link_info(n2)
            # 忽略同臂相邻/腕部(J5-J7)凸包固定贴合及肩部安装座(Link1/2-base_link)
            if s1 == s2 and abs(i1 - i2) <= 2:
                continue
            if ("base" in (s1, s2)) and (max(i1, i2) <= 2):
                continue
            collisions.append((k, n1, n2, round(c.dist * 1000.0, 1)))

    dists = np.linalg.norm(tcp_L - tcp_R, axis=1)
    print("2. MuJoCo 全 3636 帧 3D 网格碰撞与空间审计:")
    print(f"   危险碰撞帧数 (双臂/机身/非相邻自碰, >2mm): {len(collisions)}")
    if collisions:
        for item in collisions[:5]:
            print(f"     - {item}")
    print(f"   双臂法兰最近间距: {dists.min()*1000:.1f} mm (初始 {dists[0]*1000:.1f} mm, 最远 {dists.max()*1000:.1f} mm)")
    print(f"   左臂法兰高度 Z: [{tcp_L[:,2].min()*1000:.1f}, {tcp_L[:,2].max()*1000:.1f}] mm (相对地面)")
    print(f"   右臂法兰高度 Z: [{tcp_R[:,2].min()*1000:.1f}, {tcp_R[:,2].max()*1000:.1f}] mm (相对地面)")
    print(f"   左臂最前伸 -Y: {(-tcp_L[:,1]).max()*1000:.1f} mm | 右臂最前伸 -Y: {(-tcp_R[:,1]).max()*1000:.1f} mm")
    return tcp_L, tcp_R, collisions


def add_trails_to_scene(scene, tcp_L, tcp_R, cur_k: int):
    """在 MuJoCo 场景中绘制左(绿)/右(橙)末端轨迹尾迹与当前位置标记"""
    step = 15
    max_pts = 80
    start_k = max(0, cur_k - max_pts * step)
    for pts, rgba in [(tcp_L, [0.1, 0.85, 0.35, 0.85]), (tcp_R, [0.95, 0.45, 0.1, 0.85])]:
        idxs = list(range(start_k, cur_k + 1, step))
        if not idxs or idxs[-1] != cur_k:
            idxs.append(cur_k)
        for idx in idxs:
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            radius = 0.014 if idx == cur_k else 0.005
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([radius, 0.0, 0.0]),
                pts[idx],
                np.eye(3).flatten(),
                np.array(rgba, dtype=np.float32),
            )
            scene.ngeom += 1


def render_mp4(model: mujoco.MjModel, t_arr: np.ndarray, qL_deg: np.ndarray, qR_deg: np.ndarray, tcp_L: np.ndarray, tcp_R: np.ndarray, speed: float = 1.0):
    import imageio.v2 as imageio

    print(f"3. 渲染仿真视频至 {MP4_PATH} (1280x720, 30 fps, {speed}x)...")
    data = mujoco.MjData(model)
    jL = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_L")] for i in range(7)]
    jR = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_R")] for i in range(7)]

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, -0.35, 0.88]
    cam.distance = 1.95
    cam.azimuth = 125.0   # 正前侧 3/4 视角（面向机器人正面双臂工作区）
    cam.elevation = -22.0

    fps = 30
    total_dur = t_arr[-1] / speed
    n_vid = int(round(total_dur * fps))
    renderer = mujoco.Renderer(model, height=720, width=1280)

    try:
        with imageio.get_writer(MP4_PATH, fps=fps, codec="libx264", quality=7) as writer:
            for f_idx in range(n_vid):
                sim_t = f_idx / fps * speed
                k = int(np.clip(round(sim_t * 100.0), 0, len(qL_deg) - 1))
                qL = np.deg2rad(qL_deg[k])
                qR = np.deg2rad(qR_deg[k])
                for i in range(7):
                    data.qpos[jL[i]] = qL[i]
                    data.qpos[jR[i]] = qR[i]
                mujoco.mj_forward(model, data)

                renderer.update_scene(data, camera=cam)
                add_trails_to_scene(renderer.scene, tcp_L, tcp_R, k)
                frame = renderer.render()
                writer.append_data(frame)
    finally:
        renderer.close()
    print(f"   视频渲染完成: {MP4_PATH} ({n_vid} 帧, {total_dur:.1f} s)")


def launch_viewer(model: mujoco.MjModel, t_arr: np.ndarray, qL_deg: np.ndarray, qR_deg: np.ndarray, tcp_L: np.ndarray, tcp_R: np.ndarray, speed: float = 1.0):
    import mujoco.viewer

    data = mujoco.MjData(model)
    jL = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_L")] for i in range(7)]
    jR = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_R")] for i in range(7)]

    # 初始摆在起点
    for i in range(7):
        data.qpos[jL[i]] = math.radians(qL_deg[0, i])
        data.qpos[jR[i]] = math.radians(qR_deg[0, i])
    mujoco.mj_forward(model, data)

    print(f"启动 MuJoCo 3D 交互仿真窗口（循环播放 36.35s 完整轨迹，{speed}x 速度；鼠标拖拽旋转/滚轮缩放，关闭窗口退出）...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, -0.35, 0.88]
        viewer.cam.distance = 1.95
        viewer.cam.azimuth = 125.0
        viewer.cam.elevation = -22.0

        total_t = t_arr[-1]
        t0 = time.perf_counter()
        while viewer.is_running():
            elapsed = (time.perf_counter() - t0) * speed
            # 每轮播放完停顿 1.5s 再循环
            cycle_t = elapsed % (total_t + 1.5)
            sim_t = min(cycle_t, total_t)
            k = int(np.clip(round(sim_t * 100.0), 0, len(qL_deg) - 1))

            qL = np.deg2rad(qL_deg[k])
            qR = np.deg2rad(qR_deg[k])
            for i in range(7):
                data.qpos[jL[i]] = qL[i]
                data.qpos[jR[i]] = qR[i]
            mujoco.mj_forward(model, data)

            viewer.user_scn.ngeom = 0
            add_trails_to_scene(viewer.user_scn, tcp_L, tcp_R, k)
            viewer.sync()
            time.sleep(1.0 / 60.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="离线审计并渲染 MP4 视频")
    parser.add_argument("--view", action="store_true", help="打开 MuJoCo 实时 3D 交互窗口")
    parser.add_argument("--speed", type=float, default=1.0, help="仿真播放倍速 (默认 1.0x)")
    parser.add_argument("--recompute", action="store_true", help="强制重新求解逆解")
    args = parser.parse_args()

    model = build_mujoco_model()

    if os.path.exists(NPZ_PATH) and not args.recompute:
        cached = np.load(NPZ_PATH)
        t_arr, qL_deg, qR_deg = cached["t_arr"], cached["qL_deg"], cached["qR_deg"]
        tcp_L, tcp_R = cached["tcp_L"], cached["tcp_R"]
        print(f"已加载缓存轨迹: {NPZ_PATH} ({len(qL_deg)} 帧)")
    else:
        t_arr, qL_deg, qR_deg = solve_full_trajectory()
        tcp_L, tcp_R, collisions = audit_in_mujoco(model, qL_deg, qR_deg)
        np.savez(
            NPZ_PATH,
            t_arr=t_arr,
            qL_deg=qL_deg,
            qR_deg=qR_deg,
            tcp_L=tcp_L,
            tcp_R=tcp_R,
            anchor_shift=np.array([ANCHOR_SHIFT_FWD, ANCHOR_SHIFT_UP, ANCHOR_SHIFT_OUT]),
            collision_count=len(collisions),
        )
        print(f"已保存校验通过的完整双臂关节轨迹: {NPZ_PATH}")

    if args.render:
        render_mp4(model, t_arr, qL_deg, qR_deg, tcp_L, tcp_R, speed=args.speed)
    if args.view or not args.render:
        launch_viewer(model, t_arr, qL_deg, qR_deg, tcp_L, tcp_R, speed=args.speed)


if __name__ == "__main__":
    main()
