#!/usr/bin/env python3
"""
天机 Marvin Pro (505_696URDF) 完整双臂长轨迹 MuJoCo 仿真演示与碰撞校验脚本。

用法:
  1) 离线全帧 IK + 3D 网格碰撞审计 + 渲染 MP4 视频:
     python3 sim_long_trajectory.py --render --no-view
  2) 启动本地实时 3D 交互仿真窗口 (循环播放整段轨迹):
     python3 sim_long_trajectory.py --view --speed 1.0
  3) 使用合成示例轨迹进行端到端无硬件复现:
     python3 sim_long_trajectory.py --csv examples/sample_poses.csv --npz examples/sample_verified.npz --recompute --render --no-view
"""
import argparse
import math
import os
import re
import time

import mujoco
import numpy as np

from common import (
    Q_INIT_A,
    Q_INIT_B,
    R_MAP_A,
    R_MAP_B,
    import_marvin_kine,
    load_pose_csv,
    resolve_cfg_path,
    resolve_default_csv_path,
    resolve_default_mp4_path,
    resolve_default_npz_path,
    resolve_sdk_root,
    resolve_urdf_paths,
)

# 经全帧 IK 与 MuJoCo 3D 网格碰撞搜索得到的零碰撞工作空间锚点偏移（mm）
ANCHOR_SHIFT_FWD = 80.0   # 向前 +80 mm
ANCHOR_SHIFT_UP = 160.0   # 向上 +160 mm
ANCHOR_SHIFT_OUT = 40.0   # 两侧各外展 +40 mm


def build_mujoco_model(urdf_path: str, mesh_dir: str) -> mujoco.MjModel:
    """加载 505_696_with_jiazhao.urdf 并补充地面/灯光/参考桌面。"""
    if not os.path.isfile(urdf_path):
        raise FileNotFoundError(
            f"找不到双臂 URDF 文件: {urdf_path}\n"
            "请准备 505_696URDF 模型目录，并通过 --urdf / --mesh-dir 或环境变量 MARVIN_URDF_DIR 指定路径。"
        )
    with open(urdf_path, "r", encoding="utf-8") as f:
        urdf_xml = f.read()

    # 优先使用简化版 base_link.STL 满足网格面数限制并提升加载与渲染速度
    simplified_base = os.path.join(mesh_dir, "meshes_simplified", "base_link.STL")
    if os.path.isfile(simplified_base):
        urdf_xml = urdf_xml.replace(
            "package://505_696_with_jiazhao/meshes/base_link.STL",
            simplified_base,
        )
    else:
        print(f"[提示] 未找到简化网格 {simplified_base}，将使用原始 base_link.STL")

    urdf_xml = urdf_xml.replace("package://505_696_with_jiazhao/meshes/", mesh_dir.rstrip("/") + "/")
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


def solve_full_trajectory(
    csv_path: str,
    sdk_root: str,
    cfg_path: str,
    shift_fwd: float = ANCHOR_SHIFT_FWD,
    shift_up: float = ANCHOR_SHIFT_UP,
    shift_out: float = ANCHOR_SHIFT_OUT,
):
    """加载完整 CSV 并使用 Marvin_Kine 求解双臂关节轨迹（单位：度）。"""
    Marvin_Kine, FX_InvKineSolvePara = import_marvin_kine(sdk_root)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(
            f"找不到运动学配置文件: {cfg_path}\n"
            "请确认 CommonConfig/ 下仅保留与机型匹配的 ccs_m6_40.MvKDCfg，或通过 --cfg 指定路径。"
        )

    print(f"1. 读取轨迹: {csv_path}")
    t_arr, seg = load_pose_csv(csv_path)
    n_frames = len(t_arr)
    print(f"   共 {n_frames} 帧 ({t_arr[-1]:.2f} s @ ~100 Hz)")

    q_trajs = {}
    for arm_idx, hand, name, q_init, R_map, up_sign in [
        (0, "left", "A 臂(左臂)", Q_INIT_A, R_MAP_A, -1),
        (1, "right", "B 臂(右臂)", Q_INIT_B, R_MAP_B, +1),
    ]:
        kk = Marvin_Kine()
        kk.log_switch(0)
        cfg = kk.load_config(arm_type=arm_idx, config_path=cfg_path)
        kk.initial_kine(cfg["TYPE"][arm_idx], cfg["DH"][arm_idx], cfg["PNVA"][arm_idx], cfg["BD"][arm_idx])

        gpos, R_list = seg[hand]
        dp = (R_map @ (gpos - gpos[0]).T).T
        R0 = R_list[0]

        T0 = np.array(kk.fk(q_init), dtype=float)
        T0_adj = T0.copy()
        T0_adj[0, 3] += shift_fwd
        T0_adj[1, 3] += up_sign * shift_up
        T0_adj[2, 3] += shift_out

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

        dq_100 = np.max(np.abs(np.diff(qs, axis=0)), axis=1) * 100.0 if n_frames > 1 else np.zeros(1)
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
    """逐帧 3D 网格碰撞检测与工作空间边界统计。"""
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
    print(f"2. MuJoCo 全 {n} 帧 3D 网格碰撞与空间审计:")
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
    """在 MuJoCo 场景中绘制左(绿)/右(橙)末端轨迹尾迹与当前位置标记。"""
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


def render_mp4(
    model: mujoco.MjModel,
    t_arr: np.ndarray,
    qL_deg: np.ndarray,
    qR_deg: np.ndarray,
    tcp_L: np.ndarray,
    tcp_R: np.ndarray,
    mp4_path: str,
    speed: float = 1.0,
):
    import imageio.v2 as imageio

    os.makedirs(os.path.dirname(os.path.abspath(mp4_path)), exist_ok=True)
    print(f"3. 渲染仿真视频至 {mp4_path} (1280x720, 30 fps, {speed}x)...")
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
    total_dur = max(t_arr[-1] / speed, 1.0 / fps)
    n_vid = int(round(total_dur * fps))
    renderer = mujoco.Renderer(model, height=720, width=1280)

    try:
        with imageio.get_writer(mp4_path, fps=fps, codec="libx264", quality=7) as writer:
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
    print(f"   视频渲染完成: {mp4_path} ({n_vid} 帧, {total_dur:.1f} s)")


def launch_viewer(
    model: mujoco.MjModel,
    t_arr: np.ndarray,
    qL_deg: np.ndarray,
    qR_deg: np.ndarray,
    tcp_L: np.ndarray,
    tcp_R: np.ndarray,
    speed: float = 1.0,
):
    import mujoco.viewer

    data = mujoco.MjData(model)
    jL = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_L")] for i in range(7)]
    jR = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i+1}_R")] for i in range(7)]

    for i in range(7):
        data.qpos[jL[i]] = math.radians(qL_deg[0, i])
        data.qpos[jR[i]] = math.radians(qR_deg[0, i])
    mujoco.mj_forward(model, data)

    total_t = t_arr[-1]
    print(f"启动 MuJoCo 3D 交互仿真窗口（循环播放 {total_t:.2f}s 完整轨迹，{speed}x 速度；鼠标拖拽旋转/滚轮缩放，关闭窗口退出）...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, -0.35, 0.88]
        viewer.cam.distance = 1.95
        viewer.cam.azimuth = 125.0
        viewer.cam.elevation = -22.0

        t0 = time.perf_counter()
        while viewer.is_running():
            elapsed = (time.perf_counter() - t0) * speed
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


def parse_args():
    parser = argparse.ArgumentParser(description="Marvin Pro 双臂长轨迹离线 IK、MuJoCo 碰撞审计与仿真脚本")
    parser.add_argument("--csv", default=None, help="输入双手位姿 CSV 路径（默认读环境变量 UMI_POSES_CSV 或项目根目录）")
    parser.add_argument("--npz", default=None, help="输出/读取的校验缓存 .npz 路径")
    parser.add_argument("--mp4", default=None, help="渲染视频输出 .mp4 路径")
    parser.add_argument("--sdk-root", default=None, help="TJ_FX_ROBOT_CONTRL_SDK 根目录")
    parser.add_argument("--cfg", default=None, help="机型运动学配置文件路径 (.MvKDCfg)")
    parser.add_argument("--urdf", default=None, help="双臂 URDF 文件路径")
    parser.add_argument("--mesh-dir", default=None, help="双臂 URDF meshes 目录")
    parser.add_argument("--shift-fwd", type=float, default=ANCHOR_SHIFT_FWD, help="锚点向前偏移 (mm)")
    parser.add_argument("--shift-up", type=float, default=ANCHOR_SHIFT_UP, help="锚点向上偏移 (mm)")
    parser.add_argument("--shift-out", type=float, default=ANCHOR_SHIFT_OUT, help="锚点两侧外展偏移 (mm)")
    parser.add_argument("--render", action="store_true", help="离线审计并渲染 MP4 视频")
    parser.add_argument("--view", action="store_true", help="打开 MuJoCo 实时 3D 交互窗口")
    parser.add_argument("--no-view", action="store_true", help="仅做离线审计/渲染，不启动 GUI 窗口（适合无头环境）")
    parser.add_argument("--speed", type=float, default=1.0, help="仿真播放倍速 (默认 1.0x)")
    parser.add_argument("--recompute", action="store_true", help="强制重新求解逆解与碰撞审计")
    return parser.parse_args()


def main():
    args = parse_args()
    sdk_root = resolve_sdk_root(args.sdk_root)
    cfg_path = resolve_cfg_path(sdk_root, args.cfg)
    urdf_path, mesh_dir = resolve_urdf_paths(args.urdf, args.mesh_dir)
    csv_path = os.path.abspath(os.path.expanduser(args.csv)) if args.csv else resolve_default_csv_path()
    npz_path = os.path.abspath(os.path.expanduser(args.npz)) if args.npz else resolve_default_npz_path()
    mp4_path = os.path.abspath(os.path.expanduser(args.mp4)) if args.mp4 else resolve_default_mp4_path()

    model = build_mujoco_model(urdf_path, mesh_dir)

    if os.path.exists(npz_path) and not args.recompute:
        cached = np.load(npz_path)
        t_arr, qL_deg, qR_deg = cached["t_arr"], cached["qL_deg"], cached["qR_deg"]
        tcp_L, tcp_R = cached["tcp_L"], cached["tcp_R"]
        col_cnt = int(cached["collision_count"]) if "collision_count" in cached else -1
        print(f"已加载缓存轨迹: {npz_path} ({len(qL_deg)} 帧, collision_count={col_cnt})")
    else:
        t_arr, qL_deg, qR_deg = solve_full_trajectory(
            csv_path,
            sdk_root,
            cfg_path,
            shift_fwd=args.shift_fwd,
            shift_up=args.shift_up,
            shift_out=args.shift_out,
        )
        tcp_L, tcp_R, collisions = audit_in_mujoco(model, qL_deg, qR_deg)
        os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
        np.savez(
            npz_path,
            t_arr=t_arr,
            qL_deg=qL_deg,
            qR_deg=qR_deg,
            tcp_L=tcp_L,
            tcp_R=tcp_R,
            anchor_shift=np.array([args.shift_fwd, args.shift_up, args.shift_out]),
            collision_count=len(collisions),
        )
        print(f"已保存校验通过的完整双臂关节轨迹: {npz_path}")

    if args.render:
        render_mp4(model, t_arr, qL_deg, qR_deg, tcp_L, tcp_R, mp4_path, speed=args.speed)
    if (args.view or not args.render) and not args.no_view:
        launch_viewer(model, t_arr, qL_deg, qR_deg, tcp_L, tcp_R, speed=args.speed)


if __name__ == "__main__":
    main()
