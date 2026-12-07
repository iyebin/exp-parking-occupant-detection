import os
import math
import random
import bpy
import numpy as np
from mathutils import Euler, Vector, Quaternion
from bpy_extras.object_utils import world_to_camera_view

# ==========================================
# [설정 영역] 코나 Armature.003 스케일 조정 + 단독 좌/우 40장씩 (총 80장)
# ==========================================
OUTPUT_DIR  = r"C:\Users\user\Desktop\kona_rear_right_80"
FILE_PREFIX = "kona_rr_1p"

COUNT_PAIRS = 40          # 좌·우 1쌍씩 40회 = 총 80장 (R 40장 + L 40장)
SIDES_ORDER = ["R", "L"]  # 오른쪽 -> 왼쪽 번갈아 촬영

SIDE_CONFIG = {
    "L": ("NoIR_Side_L", "IR_Side_L"),
    "R": ("NoIR_Side_R", "IR_Side_R"),
}

TARGET_RIG_NAME = "Armature.003"  # 촬영 대상 (이 외의 Armature는 자동 숨김)
SCALE_MULT      = 0.92            # 원본 크기 대비 92%로 축소 (원복은 1.0, 더 줄이려면 0.88)
POSE_SCALE      = 0.90            # 자세 변형 강도

SAVE_YOLO_LABELS = True
PERSON_CLASS_ID  = 0
CLASS_NAMES      = ["person"]

IMAGE_FORMAT  = 'PNG'             # 'PNG' 또는 'JPEG'
SKIP_EXISTING = True
RANDOM_SEED   = 20261213

# [1. 3D 환경 아주 미세하게 변형]
CAM_LOC_JITTER   = (0.008, 0.008, 0.006)  # 카메라 위치 변동 (0.6~0.8cm 이내)
CAM_ROT_JITTER   = (0.4, 0.4, 0.4)        # 카메라 각도 변동 (0.4도 이내)
LIGHT_LOC_JITTER = (0.08, 0.08, 0.05)     # IR 조명 위치 변동 (유리 반사 미세 변화)
LIGHT_ROT_JITTER = (2.5, 2.5, 2.5)        # IR 조명 각도 변동 (도)
LIGHT_POWER_MULT = (0.85, 1.18)           # IR 조명 출력 변동 배율
WORLD_STR_MULT   = (0.80, 1.20)           # 주변 환경광 밝기 변동 배율

# [2. 2D 후처리 증강 (약하게)]
AUG_BRIGHTNESS     = (-0.05, 0.05)
AUG_CONTRAST       = (0.92, 1.10)
AUG_NOISE_STD      = (0.004, 0.015)
AUG_GLARE_THRESH   = 0.78
AUG_GLARE_STRENGTH = (0.10, 0.28)
# ==========================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
scene = bpy.context.scene

# 1. 카메라, 조명, 환경광 탐색
cams, lights = {}, {}
for side, (cam_name, light_name) in SIDE_CONFIG.items():
    cams[side]   = bpy.data.objects.get(cam_name)
    lights[side] = bpy.data.objects.get(light_name)

for s in SIDES_ORDER:
    if not cams.get(s) or cams[s].type != 'CAMERA':
        all_cams = [o.name for o in bpy.data.objects if o.type == 'CAMERA']
        raise RuntimeError(f"'{SIDE_CONFIG[s][0]}' 카메라를 찾을 수 없습니다. 현재 목록: {all_cams}")

bg_node = None
orig_bg_strength = None
if scene.world and scene.world.use_nodes and scene.world.node_tree:
    for n in scene.world.node_tree.nodes:
        if n.type == 'BACKGROUND':
            bg_node = n
            orig_bg_strength = n.inputs[1].default_value
            break

# 2. 타겟 Armature 탐색 및 스케일 맞춤 (반복 실행 시 누적 축소 방지)
target_rig = bpy.data.objects.get(TARGET_RIG_NAME)
if not target_rig or target_rig.type != 'ARMATURE':
    all_arms = [o.name for o in bpy.data.objects if o.type == 'ARMATURE']
    raise RuntimeError(f"'{TARGET_RIG_NAME}'을(를) 찾을 수 없습니다. 현재 목록: {all_arms}")

if "_orig_scale" not in target_rig:
    target_rig["_orig_scale"] = tuple(target_rig.scale)
target_rig.scale = Vector(target_rig["_orig_scale"]) * SCALE_MULT

other_rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE' and o != target_rig]

# 3. 안전장치: 키프레임(Action) 정리
def ensure_no_animation(arm):
    has_obj_anim  = bool(arm.animation_data and (arm.animation_data.action or len(arm.animation_data.nla_tracks) > 0))
    has_data_anim = bool(arm.data.animation_data and (arm.data.animation_data.action or len(arm.data.animation_data.nla_tracks) > 0))
    if not has_obj_anim and not has_data_anim:
        return

    obj_loc, obj_mode = arm.location.copy(), arm.rotation_mode
    obj_eul, obj_quat, obj_scl = arm.rotation_euler.copy(), arm.rotation_quaternion.copy(), arm.scale.copy()
    snap = {
        pb.name: (
            pb.rotation_mode, pb.location.copy(),
            pb.rotation_quaternion.copy(), pb.rotation_euler.copy(),
            tuple(pb.rotation_axis_angle), pb.scale.copy(),
        )
        for pb in arm.pose.bones
    }
    arm.animation_data_clear()
    if arm.data:
        arm.data.animation_data_clear()

    arm.location, arm.rotation_mode = obj_loc, obj_mode
    arm.rotation_euler, arm.rotation_quaternion, arm.scale = obj_eul, obj_quat, obj_scl
    for bname, (mode, loc, quat, eul, aa, scl) in snap.items():
        pb = arm.pose.bones.get(bname)
        if not pb:
            continue
        pb.rotation_mode = mode
        pb.location = loc
        pb.rotation_quaternion = quat
        pb.rotation_euler = eul
        pb.rotation_axis_angle = aa
        pb.scale = scl
    print(f"[키프레임 자동 정리] {arm.name}")

ensure_no_animation(target_rig)

# 4. 출력 폴더 생성
img_dir = os.path.join(OUTPUT_DIR, "images")
lbl_dir = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(img_dir, exist_ok=True)
if SAVE_YOLO_LABELS:
    os.makedirs(lbl_dir, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(CLASS_NAMES) + "\n")

# 5. 유틸리티 함수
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

def activate_side(side):
    scene.camera = cams[side]
    for s, l_obj in lights.items():
        if l_obj is None:
            continue
        is_on = (s == side)
        l_obj.hide_render = not is_on
        l_obj.hide_viewport = not is_on

def jitter_transform(obj, base_loc, base_rot, loc_range, rot_deg_range):
    dx = random.uniform(-loc_range[0], loc_range[0])
    dy = random.uniform(-loc_range[1], loc_range[1])
    dz = random.uniform(-loc_range[2], loc_range[2])
    obj.location = base_loc + Vector((dx, dy, dz))

    rx = math.radians(random.uniform(-rot_deg_range[0], rot_deg_range[0]))
    ry = math.radians(random.uniform(-rot_deg_range[1], rot_deg_range[1]))
    rz = math.radians(random.uniform(-rot_deg_range[2], rot_deg_range[2]))
    obj.rotation_euler = Euler((base_rot.x + rx, base_rot.y + ry, base_rot.z + rz), base_rot.order)

def snapshot_pose(rig):
    snap = {}
    for pb in rig.pose.bones:
        snap[pb.name] = (
            pb.rotation_mode,
            pb.rotation_quaternion.copy(),
            pb.rotation_euler.copy(),
            tuple(pb.rotation_axis_angle),
            pb.location.copy(),
        )
    return snap

def restore_pose(rig, snap):
    for name, (mode, quat, eul, aa, loc) in snap.items():
        pb = rig.pose.bones.get(name)
        if not pb:
            continue
        pb.rotation_mode = mode
        pb.rotation_quaternion = quat.copy()
        pb.rotation_euler = eul.copy()
        pb.rotation_axis_angle = aa
        pb.location = loc.copy()

# [자세 변형 규칙 & 프리셋 (숙이는 자세 제외)]
BONE_JITTER_RULES = [
    (("head",),                           ( 6.0, 14.0,  6.0)),
    (("neck",),                           ( 4.0,  8.0,  4.0)),
    (("spine2", "spine_03", "chest"),     ( 3.0,  6.0,  3.5)),
    (("spine1", "spine_02", "spine"),     ( 2.5,  4.0,  3.0)),
    (("shoulder", "clavicle"),            ( 4.0,  4.0,  4.0)),
    (("forearm", "lowerarm"),             (10.0,  8.0,  8.0)),
    (("upperarm", "arm"),                 ( 8.0,  8.0,  6.0)),
]
EXCLUDE_BONES = ("hips", "pelvis", "root", "leg", "thigh", "foot", "toe", "hand", "finger", "thumb")

POSE_PRESETS = [
    {"name": "정면_편안함",    "head": ( 0,   0,  0), "neck": ( 0,   0,  0), "chest": ( 0,  0, 0)},
    {"name": "왼쪽_실내보기",  "head": ( 0,  22,  3), "neck": ( 0,  12,  2), "chest": ( 0,  6, 0)},
    {"name": "오른쪽_창밖보기", "head": ( 0, -22, -3), "neck": ( 0, -12, -2), "chest": ( 0, -6, 0)},
    {"name": "살짝_기대기",    "head": (-4,  -8, -5), "neck": (-3,  -4, -3), "chest": (-4, -3, -3)},
    {"name": "고개_갸우뚱",    "head": (-2,  10,  7), "neck": (-1,   5,  4), "chest": ( 0,  3, 2)},
]

def get_bone_jitter_deg(bone_name):
    low = bone_name.lower().split(":")[-1]
    if any(ex in low for ex in EXCLUDE_BONES):
        return None
    for keys, degs in BONE_JITTER_RULES:
        if any(k in low for k in keys):
            return degs
    return None

def get_preset_offset_deg(bone_name, preset):
    low = bone_name.lower().split(":")[-1]
    if "head" in low:
        return preset["head"]
    if "neck" in low:
        return preset["neck"]
    if any(k in low for k in ("spine2", "spine_03", "chest")):
        return preset["chest"]
    return (0.0, 0.0, 0.0)

def apply_diverse_pose(rig, base_snap, scale=1.0):
    restore_pose(rig, base_snap)
    preset = random.choice(POSE_PRESETS)

    for pb in rig.pose.bones:
        degs = get_bone_jitter_deg(pb.name)
        if not degs:
            continue

        px, py, pz = get_preset_offset_deg(pb.name, preset)
        rx = math.radians((px + random.uniform(-degs[0], degs[0])) * scale)
        ry = math.radians((py + random.uniform(-degs[1], degs[1])) * scale)
        rz = math.radians((pz + random.uniform(-degs[2], degs[2])) * scale)
        delta_q = Euler((rx, ry, rz), 'XYZ').to_quaternion()

        if pb.rotation_mode == 'QUATERNION':
            pb.rotation_quaternion = (pb.rotation_quaternion @ delta_q).normalized()
        elif pb.rotation_mode == 'AXIS_ANGLE':
            aa = pb.rotation_axis_angle
            cur_q = Quaternion(Vector((aa[1], aa[2], aa[3])), aa[0])
            new_axis, new_angle = (cur_q @ delta_q).to_axis_angle()
            pb.rotation_axis_angle = (new_angle, new_axis.x, new_axis.y, new_axis.z)
        else:
            base_q = pb.rotation_euler.to_quaternion()
            pb.rotation_euler = (base_q @ delta_q).to_euler(pb.rotation_mode)

    return preset["name"]

# 6. 유리창 투과 레이캐스트 기반 YOLO 가시 영역 바운딩박스 계산
GLASS_KEYWORDS   = ("glass", "window", "windshield", "windscreen", "tint", "vitre", "glaz")
EXCLUDE_MAT_KEYS = ("lamp", "light", "head", "tail", "fog", "mirror", "chrome", "metal", "pg_")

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

GLASS_MATS = collect_glass_materials()

def is_glass_hit(hit_obj, poly_idx, depsgraph):
    if not hit_obj or hit_obj.type != 'MESH' or not hit_obj.data:
        return False
    mats = hit_obj.data.materials
    if not mats:
        return False
    try:
        eo = hit_obj.evaluated_get(depsgraph)
        mat_idx = eo.data.polygons[poly_idx].material_index
        if 0 <= mat_idx < len(mats) and mats[mat_idx] in GLASS_MATS:
            return True
    except Exception:
        pass
    return any(m in GLASS_MATS for m in mats)

def compute_visible_yolo_bbox(cam_obj, rig, depsgraph, max_samples=450, pad=0.008):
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
            if is_glass_hit(hit_obj, poly_idx, depsgraph):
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

# 7. 후처리 증강 (밝기/대비 + 빛번짐 + 가우시안 노이즈)
def box_blur_2d(img, radius=8):
    if radius <= 0:
        return img
    k = 2 * radius + 1
    pad_x = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    cs_x = np.pad(np.cumsum(pad_x, axis=1), ((0, 0), (1, 0), (0, 0)), mode='constant')
    blur_x = (cs_x[:, k:, :] - cs_x[:, :-k, :]) / k
    pad_y = np.pad(blur_x, ((radius, radius), (0, 0), (0, 0)), mode='edge')
    cs_y = np.pad(np.cumsum(pad_y, axis=0), ((1, 0), (0, 0), (0, 0)), mode='constant')
    blur_y = (cs_y[k:, :, :] - cs_y[:-k, :, :]) / k
    return blur_y

def apply_augmentations_to_file(filepath):
    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        pixels = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        rgb = pixels[:, :, :3]

        # (1) 빛번짐
        glare_strength = random.uniform(*AUG_GLARE_STRENGTH)
        bright_mask = np.clip((rgb - AUG_GLARE_THRESH) / max(1e-5, 1.0 - AUG_GLARE_THRESH), 0.0, 1.0)
        glow = box_blur_2d(bright_mask, radius=random.randint(6, 12))
        glow = box_blur_2d(glow, radius=random.randint(6, 12))
        rgb = rgb + glow * glare_strength

        # (2) 밝기 / 대비
        contrast = random.uniform(*AUG_CONTRAST)
        brightness = random.uniform(*AUG_BRIGHTNESS)
        rgb = (rgb - 0.5) * contrast + 0.5 + brightness

        # (3) 가우시안 노이즈
        noise_std = random.uniform(*AUG_NOISE_STD)
        noise = np.random.normal(0.0, noise_std, rgb.shape).astype(np.float32)
        rgb = rgb + noise

        pixels[:, :, :3] = np.clip(rgb, 0.0, 1.0)
        img.pixels.foreach_set(pixels.ravel())
        img.filepath_raw = filepath
        img.file_format = IMAGE_FORMAT
        img.save()
    finally:
        bpy.data.images.remove(img)

# 8. 원본 상태 백업
target_base_pose = snapshot_pose(target_rig)
base_rigs_vis = snapshot_visibility(get_rig_hierarchy(target_rig))
for rig in other_rigs:
    base_rigs_vis.update(snapshot_visibility(get_rig_hierarchy(rig)))

base_lights_vis   = snapshot_visibility(list(lights.values()))
orig_cam_tf       = {s: (c.location.copy(), c.rotation_euler.copy()) for s, c in cams.items() if c}
orig_light_tf     = {s: (l.location.copy(), l.rotation_euler.copy()) for s, l in lights.items() if l}
orig_light_energy = {s: l.data.energy for s, l in lights.items() if (l and l.type == 'LIGHT')}

orig_camera      = scene.camera
orig_filepath    = scene.render.filepath
orig_file_format = scene.render.image_settings.file_format

ext = ".jpg" if IMAGE_FORMAT == 'JPEG' else ".png"
scene.render.image_settings.file_format = IMAGE_FORMAT
if IMAGE_FORMAT == 'JPEG':
    scene.render.image_settings.quality = 95

total_renders = COUNT_PAIRS * len(SIDES_ORDER)
done_count = 0

print(f"[코나 Armature.003 촬영 시작] 총 {total_renders}장 | 스케일={SCALE_MULT} | 경로={OUTPUT_DIR}")

try:
    # Armature.003만 표시, 나머지 탑승자 숨김
    set_rig_visible(target_rig, True)
    for rig in other_rigs:
        set_rig_visible(rig, False)

    for num in range(1, COUNT_PAIRS + 1):
        pending_sides = []
        for side in SIDES_ORDER:
            stem = f"{FILE_PREFIX}_{side}_{num:03d}"
            img_path = os.path.join(img_dir, stem + ext)
            if SKIP_EXISTING and os.path.isfile(img_path):
                done_count += 1
                print(f"[{done_count}/{total_renders}] 건너뜀(이미 존재): {stem}{ext}")
            else:
                pending_sides.append(side)

        if not pending_sides:
            continue

        pose_name = apply_diverse_pose(target_rig, target_base_pose, scale=POSE_SCALE)

        for side in pending_sides:
            done_count += 1
            stem = f"{FILE_PREFIX}_{side}_{num:03d}"
            img_path = os.path.join(img_dir, stem + ext)
            lbl_path = os.path.join(lbl_dir, stem + ".txt")

            activate_side(side)

            # 3D 환경 아주 미세하게 변형
            jitter_transform(cams[side], orig_cam_tf[side][0], orig_cam_tf[side][1], CAM_LOC_JITTER, CAM_ROT_JITTER)
            if lights.get(side):
                jitter_transform(lights[side], orig_light_tf[side][0], orig_light_tf[side][1], LIGHT_LOC_JITTER, LIGHT_ROT_JITTER)
            if side in orig_light_energy:
                lights[side].data.energy = orig_light_energy[side] * random.uniform(*LIGHT_POWER_MULT)
            if bg_node is not None and orig_bg_strength is not None:
                bg_node.inputs[1].default_value = orig_bg_strength * random.uniform(*WORLD_STR_MULT)

            bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()

            if SAVE_YOLO_LABELS:
                lines = []
                box = compute_visible_yolo_bbox(cams[side], target_rig, depsgraph)
                if box:
                    lines.append(f"{PERSON_CLASS_ID} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))

            scene.render.filepath = img_path
            bpy.ops.render.render(write_still=True)
            apply_augmentations_to_file(img_path)

            print(f"[{done_count}/{total_renders}] 저장 완료 ({pose_name}): {stem}{ext}")

finally:
    restore_pose(target_rig, target_base_pose)
    restore_visibility(base_rigs_vis)
    restore_visibility(base_lights_vis)
    for s, (loc, rot) in orig_cam_tf.items():
        cams[s].location = loc
        cams[s].rotation_euler = rot
    for s, (loc, rot) in orig_light_tf.items():
        lights[s].location = loc
        lights[s].rotation_euler = rot
    for s, energy in orig_light_energy.items():
        lights[s].data.energy = energy
    if bg_node is not None and orig_bg_strength is not None:
        bg_node.inputs[1].default_value = orig_bg_strength

    scene.camera = orig_camera
    scene.render.filepath = orig_filepath
    scene.render.image_settings.file_format = orig_file_format
    bpy.context.view_layer.update()
    print(f"[코나 Armature.003 {total_renders}장 완료] 결과 폴더: {OUTPUT_DIR}")