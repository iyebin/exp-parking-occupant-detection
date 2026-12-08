import os
import math
import bpy
from mathutils import Euler, Vector, Quaternion
from bpy_extras.object_utils import world_to_camera_view

# ==========================================
# [시나리오 2] 운전자(Armature) 단독 탑승 — 총 4장 (정자세 2장 + 고개 숙임 2장)
# ==========================================
OUTPUT_DIR  = r"C:\Users\user\Desktop\kona_s2_driver_4shots"
FILE_PREFIX = "kona_s2_driver"

DRIVER_RIG_NAME = "Armature"   # 운전자 (나머지 Armature.001 / .002 / .004 자동 숨김)
RES_X, RES_Y    = 640, 192
SIDES_ORDER     = ["R", "L"]   # 우 -> 좌 촬영

# 고개 숙임 각도 설정 (Mixamo 기준 +1.0이 숙이기 / 만약 뒤로 젖혀지면 -1.0으로 변경)
HEAD_DOWN_SIGN   = 1.0
HEAD_PITCH_DEG   = 32.0        # 머리 숙임 각도
NECK_PITCH_DEG   = 18.0        # 목 숙임 각도
SPINE2_PITCH_DEG = 10.0        # 상체(가슴) 살짝 숙임 각도

SAVE_YOLO_LABELS = True
PERSON_CLASS_ID  = 0
CLASS_NAMES      = ["person"]

# ------------------------------------------
# [확정 물리 환경설정값 — 고정]
# ------------------------------------------
TINT_850NM_TRANS  = 0.35
GLASS_IOR         = 1.52
EXPOSURE_EV       = 4.9
WORLD_BG_STRENGTH = 0.0001
BG_EMISSIVE_MULT  = 0.01

IR_NOIR_RGB  = (0.88, 0.55, 1.00)
UK_PHI_W     = 5.1
UK_BEAM_DEG  = 90.0
UK_BLEND     = 0.45
UK_RADIUS_M  = 0.06
UK_UP_M      = 0.45
UK_FWD_M     = 0.50
UK_INWARD_M  = 0.15

KEEP_ULTRAK_SETUP = True
# ==========================================

def calc_blender_spot_power(phi_w, beam_deg):
    half_rad = math.radians(beam_deg * 0.5)
    return (2.0 * phi_w) / (1.0 - math.cos(half_rad))

UK_BLENDER_W = calc_blender_spot_power(UK_PHI_W, UK_BEAM_DEG)  # ≈ 34.82 W

scene = bpy.context.scene
if scene.render.engine == 'CYCLES':
    scene.cycles.transparent_max_bounces = max(scene.cycles.transparent_max_bounces, 16)

IGNORE_PREFIXES  = ("PG_", "ExitGuard_", "BG_")
GLASS_KEYWORDS   = ("glass", "window", "windshield", "windscreen", "tint", "vitre", "glaz")
EXCLUDE_MAT_KEYS = ("lamp", "light", "head", "tail", "fog", "mirror", "chrome", "metal", "brake", "led", "signal", "emblem", "logo", "pg_")

def has_armature_ancestor(obj):
    p = obj.parent
    while p:
        if p.type == 'ARMATURE':
            return True
        p = p.parent
    return False

def is_bg_object(obj):
    if obj.name.startswith(IGNORE_PREFIXES):
        return True
    return any(c.name == "Indoor_Parking_BG" for c in obj.users_collection)

def is_car_window_material(mat):
    if not mat:
        return False
    low = mat.name.lower()
    if any(ex in low for ex in EXCLUDE_MAT_KEYS):
        return False
    if any(kw in low for kw in GLASS_KEYWORDS):
        return True
    if mat.use_nodes and mat.node_tree:
        return any(n.type in ('BSDF_GLASS', 'BSDF_TRANSPARENT') for n in mat.node_tree.nodes)
    return False

def apply_physical_850nm_glass(mat, trans_850, ior):
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = 'BLENDED'

    n, l = mat.node_tree.nodes, mat.node_tree.links
    n.clear()

    out      = n.new("ShaderNodeOutputMaterial")
    geom     = n.new("ShaderNodeNewGeometry")
    trans_t  = n.new("ShaderNodeBsdfTransparent")
    trans_bf = n.new("ShaderNodeBsdfTransparent")
    glossy   = n.new("ShaderNodeBsdfGlossy")
    fresnel  = n.new("ShaderNodeFresnel")
    mix_f    = n.new("ShaderNodeMixShader")
    mix_bf   = n.new("ShaderNodeMixShader")

    trans_t.inputs["Color"].default_value    = (trans_850, trans_850, trans_850, 1.0)
    trans_bf.inputs["Color"].default_value   = (1.0, 1.0, 1.0, 1.0)
    glossy.inputs["Color"].default_value     = (0.95, 0.85, 1.0, 1.0)
    glossy.inputs["Roughness"].default_value = 0.02
    fresnel.inputs["IOR"].default_value      = ior

    l.new(fresnel.outputs["Fac"], mix_f.inputs["Fac"])
    l.new(trans_t.outputs["BSDF"], mix_f.inputs[1])
    l.new(glossy.outputs["BSDF"], mix_f.inputs[2])

    l.new(geom.outputs["Backfacing"], mix_bf.inputs["Fac"])
    l.new(mix_f.outputs["Shader"], mix_bf.inputs[1])
    l.new(trans_bf.outputs["BSDF"], mix_bf.inputs[2])
    l.new(mix_bf.outputs["Shader"], out.inputs["Surface"])

# 1. 운전자(Armature) 확인 및 애니메이션 키프레임 정리
driver_rig = bpy.data.objects.get(DRIVER_RIG_NAME)
if not driver_rig or driver_rig.type != 'ARMATURE':
    all_arms = [o.name for o in bpy.data.objects if o.type == 'ARMATURE']
    raise RuntimeError(f"'{DRIVER_RIG_NAME}'을(를) 찾을 수 없습니다. 현재 목록: {all_arms}")

other_rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE' and o != driver_rig]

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

ensure_no_animation(driver_rig)

def get_rig_hierarchy(rig):
    return [rig] + list(rig.children_recursive)

def get_rig_meshes(rig):
    return [o for o in get_rig_hierarchy(rig) if o.type == 'MESH' and o.data]

def set_rig_visible(rig, visible):
    for o in get_rig_hierarchy(rig):
        o.hide_render = not visible
        o.hide_viewport = not visible

def snapshot_pose(rig):
    return {
        pb.name: (
            pb.rotation_mode,
            pb.rotation_quaternion.copy(),
            pb.rotation_euler.copy(),
            tuple(pb.rotation_axis_angle),
            pb.location.copy(),
        )
        for pb in rig.pose.bones
    }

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

def apply_head_down_pose(rig, base_snap):
    restore_pose(rig, base_snap)
    rotated = []
    for pb in rig.pose.bones:
        low = pb.name.lower().split(":")[-1]
        deg = 0.0
        if "head" in low and "top" not in low and "end" not in low:
            deg = HEAD_PITCH_DEG * HEAD_DOWN_SIGN
        elif "neck" in low:
            deg = NECK_PITCH_DEG * HEAD_DOWN_SIGN
        elif any(k in low for k in ("spine2", "spine_03", "chest")):
            deg = SPINE2_PITCH_DEG * HEAD_DOWN_SIGN

        if deg == 0.0:
            continue

        delta_q = Euler((math.radians(deg), 0.0, 0.0), 'XYZ').to_quaternion()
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
        rotated.append(f"{pb.name}({deg:+.0f}°)")
    print(f"  [고개 숙임 적용 본]: {rotated}")

def collect_glass_materials():
    return {mat for mat in bpy.data.materials if is_car_window_material(mat)}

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

def compute_visible_yolo_bbox(cam_obj, rig, depsgraph, glass_mats, max_samples=500, pad=0.008):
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

# 2. 차량 바운딩박스 계산 + 15% 썬팅 물리 쉐이더 적용
car_min = Vector((1e9, 1e9, 1e9))
car_max = Vector((-1e9, -1e9, -1e9))
car_mats = set()

for o in scene.objects:
    if o.type == 'MESH' and not has_armature_ancestor(o) and not is_bg_object(o):
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            car_min.x, car_min.y, car_min.z = min(car_min.x, wc.x), min(car_min.y, wc.y), min(car_min.z, wc.z)
            car_max.x, car_max.y, car_max.z = max(car_max.x, wc.x), max(car_max.y, wc.y), max(car_max.z, wc.z)
        for m in o.data.materials:
            if m:
                car_mats.add(m)

car_center   = (car_min + car_max) * 0.5
cabin_target = Vector((car_center.x, car_center.y, car_min.z + (car_max.z - car_min.z) * 0.60))

for mat in car_mats:
    if is_car_window_material(mat):
        apply_physical_850nm_glass(mat, TINT_850NM_TRANS, GLASS_IOR)

GLASS_MATS = collect_glass_materials()

# 3. 카메라 & 울트라K 8IR 투광기 세팅
SIDE_CAMS   = {"L": "NoIR_Side_L", "R": "NoIR_Side_R"}
SIDE_LIGHTS = {"L": "IR_Side_L",   "R": "IR_Side_R"}
FWD_SIGN    = {"R": +1.0,          "L": -1.0}

cams = {}
for s, cname in SIDE_CAMS.items():
    c = bpy.data.objects.get(cname)
    if not c or c.type != 'CAMERA':
        raise RuntimeError(f"카메라 '{cname}'을(를) 찾을 수 없습니다.")
    cams[s] = c

lights = {}
for s, lname in SIDE_LIGHTS.items():
    l_obj = bpy.data.objects.get(lname)
    if l_obj is None or l_obj.type != 'LIGHT':
        ldata = bpy.data.lights.new(name=lname, type='SPOT')
        l_obj = bpy.data.objects.new(name=lname, object_data=ldata)
        scene.collection.objects.link(l_obj)
    elif l_obj.data.type != 'SPOT':
        l_obj.data.type = 'SPOT'

    l_obj.parent = None
    l_obj.matrix_parent_inverse.identity()
    l_obj.constraints.clear()

    cam_mat   = cams[s].matrix_world
    cam_pos   = cam_mat.translation.copy()
    cam_right = (cam_mat.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
    to_cabin  = (cabin_target - cam_pos).normalized()

    light_pos = (
        cam_pos
        + to_cabin * UK_INWARD_M
        + cam_right * (UK_FWD_M * FWD_SIGN[s])
        + Vector((0.0, 0.0, UK_UP_M))
    )
    light_pos.z = min(light_pos.z, car_max.z + 0.85)
    aim_dir = (cabin_target - light_pos).normalized()

    l_obj.location = light_pos
    l_obj.rotation_mode = 'XYZ'
    l_obj.rotation_euler = aim_dir.to_track_quat('-Z', 'Y').to_euler('XYZ')

    d = l_obj.data
    if hasattr(d, "use_nodes"):
        d.use_nodes = False
    if hasattr(d, "normalize"):
        d.normalize = True
    d.energy           = UK_BLENDER_W
    d.color            = IR_NOIR_RGB
    d.spot_size        = math.radians(UK_BEAM_DEG)
    d.spot_blend       = UK_BLEND
    d.shadow_soft_size = UK_RADIUS_M
    lights[s] = l_obj

# 4. 환경광 및 기타 조명 암실 처리
other_lights = [o for o in scene.objects if o.type == 'LIGHT' and o not in lights.values()]
orig_other_lights_vis = {o: (o.hide_render, o.hide_viewport) for o in other_lights}
for o in other_lights:
    o.hide_render = True
    o.hide_viewport = True

orig_world_strengths = []
if scene.world and getattr(scene.world, "node_tree", None):
    for node in scene.world.node_tree.nodes:
        if node.type == 'BACKGROUND':
            orig_world_strengths.append((node, node.inputs[1].default_value))
            node.inputs[1].default_value = WORLD_BG_STRENGTH

orig_bg_emissives = []
bg_mats = {
    m for o in scene.objects
    if o.type == 'MESH' and is_bg_object(o) and o.data
    for m in o.data.materials if m
}
for mat in bg_mats:
    if not getattr(mat, "node_tree", None):
        continue
    for idx_n, node in enumerate(mat.node_tree.nodes):
        sock = None
        if node.type == 'EMISSION':
            sock = node.inputs.get("Strength")
        elif node.type == 'BSDF_PRINCIPLED':
            sock = node.inputs.get("Emission Strength")
        if sock and sock.default_value > 0:
            key = f"_orig_emissive_{idx_n}"
            if key not in mat:
                mat[key] = float(sock.default_value)
            orig_bg_emissives.append((sock, sock.default_value))
            sock.default_value = mat[key] * BG_EMISSIVE_MULT

# 5. 출력 폴더 준비 및 4장 촬영 (정자세 R/L 2장 + 고개 숙임 R/L 2장)
img_dir = os.path.join(OUTPUT_DIR, "images")
lbl_dir = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(img_dir, exist_ok=True)
if SAVE_YOLO_LABELS:
    os.makedirs(lbl_dir, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(CLASS_NAMES) + "\n")

driver_base_pose = snapshot_pose(driver_rig)
all_rig_objs = list(dict.fromkeys(
    get_rig_hierarchy(driver_rig) + [o for r in other_rigs for o in get_rig_hierarchy(r)]
))
orig_rig_vis  = {o: (o.hide_render, o.hide_viewport) for o in all_rig_objs}
orig_exposure = scene.view_settings.exposure
orig_cam      = scene.camera
orig_res      = (scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage)
orig_fp       = scene.render.filepath
orig_fmt      = scene.render.image_settings.file_format

scene.render.image_settings.file_format = 'PNG'
scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.resolution_percentage = 100
scene.view_settings.exposure = EXPOSURE_EV

poses_plan = ["normal", "head_down"]
shot_idx = 0

print("=" * 68)
print(f"[시나리오 2: 운전자({DRIVER_RIG_NAME}) 4장 촬영] 정자세 2장 + 고개 숙임 2장")
print(f"  숨김 리그: {[r.name for r in other_rigs]}")
print(f"  저장 경로: {OUTPUT_DIR}")
print("=" * 68)

try:
    set_rig_visible(driver_rig, True)
    for r in other_rigs:
        set_rig_visible(r, False)

    for pose_tag in poses_plan:
        if pose_tag == "normal":
            restore_pose(driver_rig, driver_base_pose)
        else:
            apply_head_down_pose(driver_rig, driver_base_pose)

        for side in SIDES_ORDER:
            shot_idx += 1
            stem = f"{shot_idx:02d}_{FILE_PREFIX}_{pose_tag}_{side}"
            img_path = os.path.join(img_dir, stem + ".png")
            lbl_path = os.path.join(lbl_dir, stem + ".txt")

            scene.camera = cams[side]
            for s, l_obj in lights.items():
                is_on = (s == side)
                l_obj.hide_render = not is_on
                l_obj.hide_viewport = not is_on

            bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()

            if SAVE_YOLO_LABELS:
                lines = []
                box = compute_visible_yolo_bbox(cams[side], driver_rig, depsgraph, GLASS_MATS)
                if box:
                    lines.append(f"{PERSON_CLASS_ID} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))

            scene.render.filepath = img_path
            bpy.ops.render.render(write_still=True)
            print(f"[{shot_idx}/4] 저장 완료 ({pose_tag} | {side}): {stem}.png")

finally:
    restore_pose(driver_rig, driver_base_pose)
    for o, (hr, hv) in orig_rig_vis.items():
        o.hide_render, o.hide_viewport = hr, hv
    if not KEEP_ULTRAK_SETUP:
        scene.view_settings.exposure = orig_exposure
        for node, val in orig_world_strengths:
            node.inputs[1].default_value = val
        for sock, val in orig_bg_emissives:
            sock.default_value = val
        for o, (hr, hv) in orig_other_lights_vis.items():
            o.hide_render, o.hide_viewport = hr, hv
    scene.camera = orig_cam
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = orig_res
    scene.render.filepath = orig_fp
    scene.render.image_settings.file_format = orig_fmt
    bpy.context.view_layer.update()
    print(f"[시나리오 2 완료] 총 {shot_idx}장 저장 -> {OUTPUT_DIR}")