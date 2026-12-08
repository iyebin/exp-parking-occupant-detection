"""
[Legacy / Original] 3단계: 초기 합성 데이터셋 자동 촬영 & YOLO 라벨링 (TDM 좌/우 지원)
--------------------------------------------------------------------------------
- 용도: 초기 코나/아이오닉6 학습 데이터(도메인 랜덤화용 대량 컷) 생성 스크립트 통합본
- 기존 단일 우측 전용(50장) 스크립트와 좌·우 교대(100~200장) 스크립트를 하나로 통합
  * 우측 단독 50장 모드: SIDES_TO_RENDER = ["R"], COUNT_BOTH = 25, COUNT_DRIVER_ONLY = 25
  * 우측 단독 100장 모드: SIDES_TO_RENDER = ["R"], COUNT_BOTH = 50, COUNT_DRIVER_ONLY = 50
  * 좌·우 페어 200장 모드: SIDES_TO_RENDER = ["L", "R"], COUNT_BOTH = 50, COUNT_DRIVER_ONLY = 50
- 특징:
  * .blend 파일에 저장된 조명 세팅을 그대로 사용하며 방향별 IR 조명 단독 점등(TDM)
  * 상체·머리·팔 본(Bone) 미세 랜덤 지터(±2.0°~10.0°) 적용
  * 유리창 투과 레이캐스트 기반 가시 영역 YOLO 라벨(.txt) 자동 산출
"""

import os
import math
import random
import bpy
from mathutils import Euler
from bpy_extras.object_utils import world_to_camera_view

# ==========================================
# [설정 영역]
# ==========================================
OUTPUT_DIR = r"C:\Users\user\Desktop\kona_dataset_100"

SIDES_TO_RENDER   = ["R"]   # ["R"] (우측 단독) 또는 ["L", "R"] (좌·우 페어 교대 촬영)
COUNT_BOTH        = 50      # 시나리오 1: 운전자 + 동승자(Sophie) 동시 탑승 (50장 모드 시 25)
COUNT_DRIVER_ONLY = 50      # 시나리오 2: 운전자 단독 탑승 (50장 모드 시 25)

DRIVER_NAME    = None            # None이면 PASSENGER_NAME 외의 다른 Armature 자동 탐색
PASSENGER_NAME = "Armature.001"  # 뒷좌석 동승자 (예: Sophie)
POSE_SCALE     = 1.0             # 미세 자세 변화 강도

SAVE_YOLO_LABELS   = True
DRIVER_CLASS_ID    = 0
PASSENGER_CLASS_ID = 0
CLASS_NAMES        = ["person"]

IMAGE_FORMAT  = 'PNG'   # 'PNG' 또는 'JPEG'
SKIP_EXISTING = True    # 중단 후 재실행 시 기존 파일 건너뜀
RANDOM_SEED   = 1042    # 자세 랜덤 시드
# ==========================================

random.seed(RANDOM_SEED)
scene = bpy.context.scene

SIDE_CONFIG = {
    "L": ("NoIR_Side_L", "IR_Side_L"),
    "R": ("NoIR_Side_R", "IR_Side_R"),
}

BONE_JITTER_RULES = [
    (("head",),                      (6.0, 10.0, 5.0)),
    (("neck",),                      (3.5,  5.0, 3.0)),
    (("spine2", "spine03", "chest"), (3.0,  3.5, 2.5)),
    (("spine1", "spine02", "spine"), (2.5,  2.5, 2.0)),
    (("shoulder", "clavicle"),       (2.5,  2.5, 2.5)),
    (("forearm", "lowerarm"),        (4.5,  3.5, 3.5)),
    (("upperarm", "arm"),            (3.5,  3.5, 3.5)),
]
EXCLUDE_BONES    = ("hips", "pelvis", "root", "leg", "thigh", "foot", "toe", "hand", "finger", "thumb")
GLASS_KEYWORDS   = ("glass", "window", "windshield", "windscreen", "tint", "vitre", "glaz")
EXCLUDE_MAT_KEYS = ("lamp", "light", "head", "tail", "fog", "mirror", "chrome", "metal")


def get_rig_hierarchy(rig):
    return [rig] + list(rig.children_recursive)


def get_rig_meshes(rig):
    return [o for o in get_rig_hierarchy(rig) if o.type == 'MESH' and o.data]


def set_rig_visible(rig, visible):
    for o in get_rig_hierarchy(rig):
        o.hide_render = not visible
        o.hide_viewport = not visible


def snapshot_visibility(objs):
    return {o: (o.hide_render, o.hide_viewport) for o in objs if o is not None}


def restore_visibility(snap):
    for o, (hr, hv) in snap.items():
        o.hide_render = hr
        o.hide_viewport = hv


def snapshot_pose(rig):
    return {
        pb.name: (
            pb.rotation_mode,
            pb.rotation_quaternion.copy(),
            pb.rotation_euler.copy(),
            pb.location.copy(),
        )
        for pb in rig.pose.bones
    }


def restore_pose(rig, snap):
    for name, (mode, quat, eul, loc) in snap.items():
        pb = rig.pose.bones.get(name)
        if not pb:
            continue
        pb.rotation_mode = mode
        pb.rotation_quaternion = quat.copy()
        pb.rotation_euler = eul.copy()
        pb.location = loc.copy()


def get_bone_jitter_deg(bone_name):
    low = bone_name.lower().split(":")[-1]
    if any(ex in low for ex in EXCLUDE_BONES):
        return None
    for keys, degs in BONE_JITTER_RULES:
        if any(k in low for k in keys):
            return degs
    return None


def apply_subtle_pose(rig, base_snap, scale=1.0):
    restore_pose(rig, base_snap)
    for pb in rig.pose.bones:
        degs = get_bone_jitter_deg(pb.name)
        if not degs:
            continue
        rx = math.radians(random.uniform(-degs[0], degs[0]) * scale)
        ry = math.radians(random.uniform(-degs[1], degs[1]) * scale)
        rz = math.radians(random.uniform(-degs[2], degs[2]) * scale)
        delta_q = Euler((rx, ry, rz), 'XYZ').to_quaternion()

        if pb.rotation_mode == 'QUATERNION':
            pb.rotation_quaternion = pb.rotation_quaternion @ delta_q
        else:
            base_q = pb.rotation_euler.to_quaternion()
            pb.rotation_euler = (base_q @ delta_q).to_euler(pb.rotation_mode)


def collect_glass_materials():
    glass_mats = set()
    for mat in bpy.data.materials:
        if not mat:
            continue
        low = mat.name.lower()
        if any(ex in low for ex in EXCLUDE_MAT_KEYS):
            continue
        if any(kw in low for kw in GLASS_KEYWORDS):
            glass_mats.add(mat)
            continue
        if mat.use_nodes and mat.node_tree:
            if any(n.type in ('BSDF_TRANSPARENT', 'BSDF_GLASS') for n in mat.node_tree.nodes):
                glass_mats.add(mat)
    return glass_mats


def is_glass_hit(hit_obj, poly_idx, depsgraph, glass_mats):
    if not hit_obj or hit_obj.type != 'MESH' or not hit_obj.data:
        return False
    mats = hit_obj.data.materials
    if not mats:
        return False
    try:
        eo = hit_obj.evaluated_get(depsgraph)
        mat_idx = eo.data.polygons[poly_idx].material_index
        if 0 <= mat_idx < len(mats) and mats[mat_idx] in glass_mats:
            return True
    except Exception:
        pass
    return any(m in glass_mats for m in mats)


def compute_visible_yolo_bbox(cam_obj, rig, depsgraph, glass_mats, max_samples=450, pad=0.008):
    person_meshes = set(get_rig_meshes(rig))
    if not person_meshes:
        return None

    world_pts = []
    for obj in person_meshes:
        eo = obj.evaluated_get(depsgraph)
        me = eo.to_mesh()
        try:
            n_verts = len(me.vertices)
            if n_verts == 0:
                continue
            mw = eo.matrix_world
            step = max(1, n_verts // max(1, max_samples // len(person_meshes)))
            for i in range(0, n_verts, step):
                world_pts.append(mw @ me.vertices[i].co)
        finally:
            eo.to_mesh_clear()

    if not world_pts:
        return None

    cam_pos = cam_obj.matrix_world.translation
    vis_xs, vis_ys = [], []

    for pt in world_pts:
        vec = pt - cam_pos
        dist = vec.length
        if dist < 0.05:
            continue
        direction = vec / dist
        origin = cam_pos + direction * 0.02
        rem = dist - 0.02

        for _ in range(8):
            hit, loc, _, poly_idx, hit_obj, _ = scene.ray_cast(depsgraph, origin, direction, distance=rem + 0.05)
            if not hit:
                break
            if hit_obj in person_meshes:
                co2d = world_to_camera_view(scene, cam_obj, loc)
                if co2d.z > 0.0 and -0.05 <= co2d.x <= 1.05 and -0.05 <= co2d.y <= 1.05:
                    vis_xs.append(max(0.0, min(1.0, co2d.x)))
                    vis_ys.append(max(0.0, min(1.0, 1.0 - co2d.y)))
                break
            if is_glass_hit(hit_obj, poly_idx, depsgraph, glass_mats):
                step_d = (loc - origin).length + 0.003
                origin = loc + direction * 0.003
                rem -= step_d
                if rem <= 0.0:
                    break
                continue
            break

    if len(vis_xs) < 4:
        return None

    x1 = max(0.0, min(vis_xs) - pad)
    x2 = min(1.0, max(vis_xs) + pad)
    y1 = max(0.0, min(vis_ys) - pad)
    y2 = min(1.0, max(vis_ys) + pad)
    bw, bh = x2 - x1, y2 - y1
    if bw < 0.015 or bh < 0.015:
        return None
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, bw, bh


def main():
    # 1. 좌·우 카메라 및 IR 조명 객체 매핑
    cams   = {}
    lights = {}
    for side, (cam_name, light_name) in SIDE_CONFIG.items():
        cams[side]   = bpy.data.objects.get(cam_name)
        lights[side] = bpy.data.objects.get(light_name)

    for s in SIDES_TO_RENDER:
        if s not in cams or not cams[s] or cams[s].type != 'CAMERA':
            raise RuntimeError(f"'{SIDE_CONFIG[s][0]}' 카메라를 찾을 수 없습니다.")

    # 2. 운전자 / 동승자 Armature 탐색
    passenger = bpy.data.objects.get(PASSENGER_NAME)
    if not passenger or passenger.type != 'ARMATURE':
        raise RuntimeError(f"동승자 '{PASSENGER_NAME}'을(를) 찾을 수 없습니다.")

    if DRIVER_NAME:
        driver = bpy.data.objects.get(DRIVER_NAME)
    else:
        others = [o for o in bpy.data.objects if o.type == 'ARMATURE' and o != passenger]
        driver = others[0] if others else None

    if not driver:
        all_arms = [o.name for o in bpy.data.objects if o.type == 'ARMATURE']
        raise RuntimeError(f"운전자 Armature를 찾지 못했습니다. 현재 목록: {all_arms}")

    print(f"[준비 완료] 촬영 방향={SIDES_TO_RENDER} | 운전자={driver.name} | 동승자={passenger.name}")

    # 3. 출력 폴더 생성
    img_dir = os.path.join(OUTPUT_DIR, "images")
    lbl_dir = os.path.join(OUTPUT_DIR, "labels")
    os.makedirs(img_dir, exist_ok=True)
    if SAVE_YOLO_LABELS:
        os.makedirs(lbl_dir, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(CLASS_NAMES) + "\n")

    glass_mats = collect_glass_materials()

    def activate_side(side):
        """카메라 전환 + 해당 방향 IR 조명만 단독 점등(TDM)"""
        scene.camera = cams[side]
        for s, l_obj in lights.items():
            if l_obj is None:
                continue
            is_on = (s == side)
            l_obj.hide_render = not is_on
            l_obj.hide_viewport = not is_on

    # 4. 원본 상태 백업 및 렌더링 루프
    driver_base_pose    = snapshot_pose(driver)
    passenger_base_pose = snapshot_pose(passenger)
    passenger_base_vis  = snapshot_visibility(get_rig_hierarchy(passenger))
    lights_base_vis     = snapshot_visibility(list(lights.values()))
    orig_camera         = scene.camera
    orig_filepath       = scene.render.filepath
    orig_file_format    = scene.render.image_settings.file_format

    ext = ".jpg" if IMAGE_FORMAT == 'JPEG' else ".png"
    scene.render.image_settings.file_format = IMAGE_FORMAT
    if IMAGE_FORMAT == 'JPEG':
        scene.render.image_settings.quality = 95

    jobs = (
        [("s1_both", True, i) for i in range(1, COUNT_BOTH + 1)]
        + [("s2_driver", False, i) for i in range(1, COUNT_DRIVER_ONLY + 1)]
    )
    total_renders = len(jobs) * len(SIDES_TO_RENDER)
    done_count = 0

    try:
        for prefix, show_passenger, num in jobs:
            pending_sides = []
            for side in SIDES_TO_RENDER:
                stem = f"{side}_{prefix}_{num:03d}"
                img_path = os.path.join(img_dir, stem + ext)
                if SKIP_EXISTING and os.path.isfile(img_path):
                    done_count += 1
                    print(f"[{done_count}/{total_renders}] 건너뜀(이미 존재): {stem}{ext}")
                else:
                    pending_sides.append(side)

            if not pending_sides:
                continue

            set_rig_visible(passenger, show_passenger)
            apply_subtle_pose(driver, driver_base_pose, scale=POSE_SCALE)
            if show_passenger:
                apply_subtle_pose(passenger, passenger_base_pose, scale=POSE_SCALE)

            for side in pending_sides:
                done_count += 1
                stem = f"{side}_{prefix}_{num:03d}"
                img_path = os.path.join(img_dir, stem + ext)
                lbl_path = os.path.join(lbl_dir, stem + ".txt")

                activate_side(side)
                bpy.context.view_layer.update()
                depsgraph = bpy.context.evaluated_depsgraph_get()

                if SAVE_YOLO_LABELS:
                    lines = []
                    d_box = compute_visible_yolo_bbox(cams[side], driver, depsgraph, glass_mats)
                    if d_box:
                        lines.append(f"{DRIVER_CLASS_ID} {d_box[0]:.6f} {d_box[1]:.6f} {d_box[2]:.6f} {d_box[3]:.6f}")
                    if show_passenger:
                        p_box = compute_visible_yolo_bbox(cams[side], passenger, depsgraph, glass_mats)
                        if p_box:
                            lines.append(f"{PASSENGER_CLASS_ID} {p_box[0]:.6f} {p_box[1]:.6f} {p_box[2]:.6f} {p_box[3]:.6f}")
                    with open(lbl_path, "w", encoding="utf-8") as f:
                        f.write("\n".join(lines) + ("\n" if lines else ""))

                scene.render.filepath = img_path
                bpy.ops.render.render(write_still=True)
                print(f"[{done_count}/{total_renders}] 저장 완료: {stem}{ext}")

    finally:
        restore_pose(driver, driver_base_pose)
        restore_pose(passenger, passenger_base_pose)
        restore_visibility(passenger_base_vis)
        restore_visibility(lights_base_vis)
        scene.camera = orig_camera
        scene.render.filepath = orig_filepath
        scene.render.image_settings.file_format = orig_file_format
        bpy.context.view_layer.update()
        print(f"[전체 완료] 결과 폴더: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
