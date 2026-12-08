import os
import math
import bpy
from mathutils import Euler, Vector, Quaternion
from bpy_extras.object_utils import world_to_camera_view

# ==========================================
# [시나리오 4] 3인 탑승 (운전자 + 조수석 + 뒷좌석 1명[좌/우/중])
# 3위치(L/R/C) x 6자세 x 2면(R/L) = 조명당 36장 (울트라K 36장 + YR-030 36장)
# ==========================================
RUN_ULTRAK = True   # True: 울트라K 8IR 36장 촬영
RUN_YR030  = True   # True: YR-030 비교군 36장 촬영

OUT_DIR_ULTRAK = r"C:\Users\user\Desktop\kona_s4_3p_ultrak_36shots"
OUT_DIR_YR030  = r"C:\Users\user\Desktop\kona_s4_3p_yr030_36shots"

# 좌석별 Armature 매핑
DRIVER_RIG_NAME = "Armature"      # 1열 좌 (운전자)
PSG_RIG_NAME    = "Armature.002"  # 1열 우 (조수석)
REAR_L_RIG_NAME = "Armature.004"  # 2열 좌 (뒷좌석 왼쪽)
REAR_R_RIG_NAME = "Armature.001"  # 2열 우 (뒷좌석 오른쪽)

# 촬영할 뒷좌석 위치 목록 (좌/우/중 = 36장, 좌만 찍으려면 ["rear_L"] -> 12장)
REAR_POSITIONS      = ["rear_L", "rear_R", "rear_C"]
REAR_CENTER_Z_SHIFT = 0.0         # 중앙 시트가 높거나 낮으면 미세 보정 (m 단위)

RES_X, RES_Y = 640, 192
SIDES_ORDER  = ["R", "L"]         # 우 -> 좌 촬영

# ------------------------------------------
# [허리+등+가슴+목+고개 상체 숙이기 설정]
# 특정 캐릭터가 뒤로 젖혀지면 해당 이름의 SIGN만 -1.0으로 변경
# ------------------------------------------
RIG_LEAN_SIGN = {
    DRIVER_RIG_NAME: 1.0,
    PSG_RIG_NAME:    1.0,
    REAR_L_RIG_NAME: 1.0,
    REAR_R_RIG_NAME: 1.0,
}
# 운전자는 핸들 간섭 방지를 위해 0.75 적용, 조수석·뒷좌석은 1.0
RIG_LEAN_SCALE = {
    DRIVER_RIG_NAME: 0.75,
    PSG_RIG_NAME:    1.00,
    REAR_L_RIG_NAME: 1.00,
    REAR_R_RIG_NAME: 1.00,
}

SPINE_PITCH_DEG  = 18.0   # 허리 (하부 척추)
SPINE1_PITCH_DEG = 14.0   # 등 중앙 (중부 척추)
SPINE2_PITCH_DEG = 10.0   # 가슴/상체 (상부 척추)
NECK_PITCH_DEG   = 12.0   # 목
HEAD_PITCH_DEG   = 18.0   # 머리

SAVE_YOLO_LABELS = True
PERSON_CLASS_ID  = 0
CLASS_NAMES      = ["person"]

# ------------------------------------------
# [확정 물리 환경설정값 — 시나리오 1~3과 100% 동일 고정]
# ------------------------------------------
TINT_850NM_TRANS  = 0.35
GLASS_IOR         = 1.52
EXPOSURE_EV       = 4.9
WORLD_BG_STRENGTH = 0.0001
BG_EMISSIVE_MULT  = 0.01
IR_NOIR_RGB       = (0.88, 0.55, 1.00)

# 울트라K 8IR 투광기 (17W * 30% = 5.1W, 90° -> Cycles ≈ 34.82W)
UK_PHI_W     = 5.1
UK_BEAM_DEG  = 90.0
UK_BLEND     = 0.45
UK_RADIUS_M  = 0.06
UK_UP_M      = 0.45
UK_FWD_M     = 0.50
UK_INWARD_M  = 0.15

# YR-030 카메라 직결 2구 포드 (포드당 0.15W x 2 = 0.30W, 120° -> 포드당 Cycles 0.60W)
YR_POD_PHI_W    = 0.15
YR_BEAM_DEG     = 120.0
YR_BLEND        = 0.85
YR_POD_RADIUS_M = 0.008
YR_POD_OFFSET_X = 0.028
YR_POD_OFFSET_Z = 0.015

KEEP_ULTRAK_SETUP = True
# ==========================================

def calc_blender_spot_power(phi_w, beam_deg):
    half_rad = math.radians(beam_deg * 0.5)
    return (2.0 * phi_w) / (1.0 - math.cos(half_rad))

UK_BLENDER_W     = calc_blender_spot_power(UK_PHI_W, UK_BEAM_DEG)      # ≈ 34.82 W
YR_POD_BLENDER_W = calc_blender_spot_power(YR_POD_PHI_W, YR_BEAM_DEG)  # = 0.60 W / pod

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

# 1. 4개 리그 확인 및 애니메이션 키프레임 정리
all_arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
def require_rig(name, role):
    r = bpy.data.objects.get(name)
    if not r or r.type != 'ARMATURE':
        raise RuntimeError(f"{role} '{name}'을(를) 찾을 수 없습니다. 현재 목록: {[o.name for o in all_arms]}")
    return r

driver_rig = require_rig(DRIVER_RIG_NAME, "운전자")
psg_rig    = require_rig(PSG_RIG_NAME,    "조수석")
rear_l_rig = require_rig(REAR_L_RIG_NAME, "뒷좌석 좌")
rear_r_rig = require_rig(REAR_R_RIG_NAME, "뒷좌석 우")

known_rigs = [driver_rig, psg_rig, rear_l_rig, rear_r_rig]
extra_rigs = [o for o in all_arms if o not in known_rigs]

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

for r in known_rigs:
    ensure_no_animation(r)

def get_rig_hierarchy(rig):
    return [rig] + list(rig.children_recursive)

def get_rig_meshes(rig):
    return [o for o in get_rig_hierarchy(rig) if o.type == 'MESH' and o.data]

def set_rig_visible(rig, visible):
    for o in get_rig_hierarchy(rig):
        o.hide_render = not visible
        o.hide_viewport = not visible

def get_rig_world_center(rig):
    meshes = get_rig_meshes(rig)
    if not meshes:
        return rig.matrix_world.translation.copy()
    bmin = Vector((1e9, 1e9, 1e9))
    bmax = Vector((-1e9, -1e9, -1e9))
    for m in meshes:
        for c in m.bound_box:
            wc = m.matrix_world @ Vector(c)
            bmin.x, bmin.y, bmin.z = min(bmin.x, wc.x), min(bmin.y, wc.y), min(bmin.z, wc.z)
            bmax.x, bmax.y, bmax.z = max(bmax.x, wc.x), max(bmax.y, wc.y), max(bmax.z, wc.z)
    return (bmin + bmax) * 0.5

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

_printed_lean_bones = set()

def apply_lean_forward_pose(rig, base_snap):
    """허리(Spine) -> 등(Spine1) -> 가슴(Spine2) -> 목(Neck) -> 머리(Head) 순으로 상체 전체 숙이기"""
    restore_pose(rig, base_snap)
    sign  = RIG_LEAN_SIGN.get(rig.name, 1.0)
    scale = RIG_LEAN_SCALE.get(rig.name, 1.0)
    applied = []

    for pb in rig.pose.bones:
        low = pb.name.lower().split(":")[-1]
        deg = 0.0

        # 구체적인 상위 본부터 순서대로 매칭 (중복 매칭 방지)
        if "head" in low and "top" not in low and "end" not in low:
            deg = HEAD_PITCH_DEG
        elif "neck" in low:
            deg = NECK_PITCH_DEG
        elif any(k in low for k in ("spine2", "spine_03", "upperchest", "chest")):
            deg = SPINE2_PITCH_DEG
        elif any(k in low for k in ("spine1", "spine_02")):
            deg = SPINE1_PITCH_DEG
        elif any(k in low for k in ("spine", "spine_01", "waist", "torso")):
            deg = SPINE_PITCH_DEG

        if deg == 0.0:
            continue

        final_deg = deg * scale * sign
        delta_q = Euler((math.radians(final_deg), 0.0, 0.0), 'XYZ').to_quaternion()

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

        applied.append(f"{pb.name}({final_deg:+.1f}°)")

    if rig.name not in _printed_lean_bones:
        print(f"  [상체 숙임 본 매칭 - {rig.name}]: {applied}")
        _printed_lean_bones.add(rig.name)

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

def compute_visible_yolo_bbox(cam_obj, rig, depsgraph, glass_mats, max_samples=600, pad=0.008):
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

# 뒷좌석 좌/우 중심 간 벡터 계산 (뒷좌석 중앙 이동용)
bpy.context.view_layer.update()
rear_l_orig_mw   = rear_l_rig.matrix_world.copy()
rear_l_orig_loc  = rear_l_rig.location.copy()
rear_l_center    = get_rig_world_center(rear_l_rig)
rear_r_center    = get_rig_world_center(rear_r_rig)
rear_half_shift  = (rear_r_center - rear_l_center) * 0.5
rear_center_shift = Vector((rear_half_shift.x, rear_half_shift.y, REAR_CENTER_Z_SHIFT))

# 3. 카메라, 울트라K 8IR 투광기, 임시 YR-030 포드 세팅
SIDE_CAMS   = {"L": "NoIR_Side_L", "R": "NoIR_Side_R"}
SIDE_LIGHTS = {"L": "IR_Side_L",   "R": "IR_Side_R"}
FWD_SIGN    = {"R": +1.0,          "L": -1.0}

cams = {}
for s, cname in SIDE_CAMS.items():
    c = bpy.data.objects.get(cname)
    if not c or c.type != 'CAMERA':
        raise RuntimeError(f"카메라 '{cname}'을(를) 찾을 수 없습니다.")
    cams[s] = c

uk_lights = {}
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
    uk_lights[s] = l_obj

other_lights = [o for o in scene.objects if o.type == 'LIGHT' and o not in uk_lights.values()]
orig_other_lights_vis = {o: (o.hide_render, o.hide_viewport) for o in other_lights}
orig_uk_lights_vis    = {o: (o.hide_render, o.hide_viewport) for o in uk_lights.values()}

yr_pods = {"L": [], "R": []}
created_objs, created_datas = [], []
if RUN_YR030:
    for side, cam_obj in cams.items():
        for pod_idx, sign_x in enumerate((-1.0, +1.0), start=1):
            lname = f"_TMP_YR030_{side}_Pod{pod_idx}"
            ldata = bpy.data.lights.new(name=lname, type='SPOT')
            l_obj = bpy.data.objects.new(name=lname, object_data=ldata)
            scene.collection.objects.link(l_obj)

            l_obj.parent = cam_obj
            l_obj.matrix_parent_inverse.identity()
            l_obj.location = Vector((sign_x * YR_POD_OFFSET_X, 0.0, -YR_POD_OFFSET_Z))
            l_obj.rotation_mode = 'XYZ'
            l_obj.rotation_euler = Euler((0.0, 0.0, 0.0), 'XYZ')

            if hasattr(ldata, "use_nodes"):
                ldata.use_nodes = False
            if hasattr(ldata, "normalize"):
                ldata.normalize = True
            ldata.energy           = YR_POD_BLENDER_W
            ldata.color            = IR_NOIR_RGB
            ldata.spot_size        = math.radians(YR_BEAM_DEG)
            ldata.spot_blend       = YR_BLEND
            ldata.shadow_soft_size = YR_POD_RADIUS_M

            yr_pods[side].append(l_obj)
            created_objs.append(l_obj)
            created_datas.append(ldata)

# 4. 환경광 및 기타 조명 암실 처리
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

# 5. 원본 상태 백업 및 촬영 계획 수립
base_poses = {r.name: snapshot_pose(r) for r in known_rigs}
all_rig_objs = list(dict.fromkeys(
    [o for r in all_arms for o in get_rig_hierarchy(r)]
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

# 6가지 자세 조합 x 좌·우 2면 = 위치당 12장 (3위치 x 12장 = 36장)
# (태그, 운전자숙임, 조수석숙임, 뒷좌석숙임)
POSE_COMBOS = [
    ("all_normal", False, False, False),  # 1. 전원 정자세
    ("drv_lean",   True,  False, False),  # 2. 운전자만 허리+고개 숙임
    ("psg_lean",   False, True,  False),  # 3. 조수석만 허리+고개 숙임
    ("rear_lean",  False, False, True),   # 4. 뒷좌석만 허리+고개 숙임
    ("front_lean", True,  True,  False),  # 5. 1열(운전+조수석) 둘 다 숙임
    ("all_lean",   True,  True,  True),   # 6. 3명 전원 숙임
    # 8가지 전체 조합(48장)이 필요하면 아래 2줄 주석 해제:
    # ("drv_rear_lean", True,  False, True),
    # ("psg_rear_lean", False, True,  True),
]

modes_to_run = []
if RUN_ULTRAK:
    modes_to_run.append(("ultrak", "kona_s4_3p_ultrak", OUT_DIR_ULTRAK))
if RUN_YR030:
    modes_to_run.append(("yr030",  "kona_s4_3p_yr030",  OUT_DIR_YR030))

def set_active_lighting(mode, side):
    for s, l_obj in uk_lights.items():
        on = (mode == "ultrak" and s == side)
        l_obj.hide_render = not on
        l_obj.hide_viewport = not on
    for s, pods in yr_pods.items():
        on = (mode == "yr030" and s == side)
        for p in pods:
            p.hide_render = not on
            p.hide_viewport = not on

def setup_rear_seat(pos_tag):
    """뒷좌석 좌/우/중앙 배치 후 현재 활성 뒷좌석 리그 반환"""
    rear_l_rig.matrix_world = rear_l_orig_mw.copy()
    if pos_tag == "rear_L":
        set_rig_visible(rear_l_rig, True)
        set_rig_visible(rear_r_rig, False)
        return rear_l_rig
    elif pos_tag == "rear_R":
        set_rig_visible(rear_l_rig, False)
        set_rig_visible(rear_r_rig, True)
        return rear_r_rig
    elif pos_tag == "rear_C":
        mw = rear_l_orig_mw.copy()
        mw.translation = rear_l_orig_mw.translation + rear_center_shift
        rear_l_rig.matrix_world = mw
        set_rig_visible(rear_l_rig, True)
        set_rig_visible(rear_r_rig, False)
        return rear_l_rig
    else:
        raise ValueError(f"알 수 없는 뒷좌석 위치: {pos_tag}")

total_per_mode = len(REAR_POSITIONS) * len(POSE_COMBOS) * len(SIDES_ORDER)
print("=" * 72)
print(f"[시나리오 4: 3인 탑승 촬영 시작] 모드당 {total_per_mode}장 ({len(REAR_POSITIONS)}위치 x {len(POSE_COMBOS)}자세 x 2면)")
print(f"  실행 모드: {[m[0] for m in modes_to_run]} | 뒷좌석 위치: {REAR_POSITIONS}")
print(f"  중앙 좌석 이동 벡터: ({rear_center_shift.x:+.3f}, {rear_center_shift.y:+.3f}, {rear_center_shift.z:+.3f}) m")
print("=" * 72)

try:
    set_rig_visible(driver_rig, True)
    set_rig_visible(psg_rig, True)
    for r in extra_rigs:
        set_rig_visible(r, False)

    for mode, prefix, out_dir in modes_to_run:
        img_dir = os.path.join(out_dir, "images")
        lbl_dir = os.path.join(out_dir, "labels")
        os.makedirs(img_dir, exist_ok=True)
        if SAVE_YOLO_LABELS:
            os.makedirs(lbl_dir, exist_ok=True)
            with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(CLASS_NAMES) + "\n")

        shot_idx = 0
        print(f"\n--- [{mode.upper()}] 총 {total_per_mode}장 촬영 -> {out_dir} ---")

        for pos_tag in REAR_POSITIONS:
            active_rear_rig = setup_rear_seat(pos_tag)
            active_rigs = [driver_rig, psg_rig, active_rear_rig]

            for combo_tag, drv_lean, psg_lean, rear_lean in POSE_COMBOS:
                if drv_lean:
                    apply_lean_forward_pose(driver_rig, base_poses[driver_rig.name])
                else:
                    restore_pose(driver_rig, base_poses[driver_rig.name])

                if psg_lean:
                    apply_lean_forward_pose(psg_rig, base_poses[psg_rig.name])
                else:
                    restore_pose(psg_rig, base_poses[psg_rig.name])

                if rear_lean:
                    apply_lean_forward_pose(active_rear_rig, base_poses[active_rear_rig.name])
                else:
                    restore_pose(active_rear_rig, base_poses[active_rear_rig.name])

                for side in SIDES_ORDER:
                    shot_idx += 1
                    stem = f"{shot_idx:02d}_{prefix}_{pos_tag}_{combo_tag}_{side}"
                    img_path = os.path.join(img_dir, stem + ".png")
                    lbl_path = os.path.join(lbl_dir, stem + ".txt")

                    scene.camera = cams[side]
                    set_active_lighting(mode, side)
                    bpy.context.view_layer.update()
                    depsgraph = bpy.context.evaluated_depsgraph_get()

                    if SAVE_YOLO_LABELS:
                        lines = []
                        for rig in active_rigs:
                            box = compute_visible_yolo_bbox(cams[side], rig, depsgraph, GLASS_MATS)
                            if box:
                                lines.append(f"{PERSON_CLASS_ID} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
                        with open(lbl_path, "w", encoding="utf-8") as f:
                            f.write("\n".join(lines) + ("\n" if lines else ""))

                    scene.render.filepath = img_path
                    bpy.ops.render.render(write_still=True)
                    print(f"  [{shot_idx}/{total_per_mode}] 저장 완료 ({mode} | {pos_tag} | {combo_tag} | {side})")

finally:
    rear_l_rig.matrix_world = rear_l_orig_mw.copy()
    rear_l_rig.location = rear_l_orig_loc
    for r in known_rigs:
        restore_pose(r, base_poses[r.name])
    for obj in created_objs:
        bpy.data.objects.remove(obj, do_unlink=True)
    for ldata in created_datas:
        bpy.data.lights.remove(ldata)
    for o, (hr, hv) in orig_rig_vis.items():
        o.hide_render, o.hide_viewport = hr, hv

    if KEEP_ULTRAK_SETUP:
        for l_obj in uk_lights.values():
            l_obj.hide_render = False
            l_obj.hide_viewport = False
    else:
        for o, (hr, hv) in orig_uk_lights_vis.items():
            o.hide_render, o.hide_viewport = hr, hv
        for o, (hr, hv) in orig_other_lights_vis.items():
            o.hide_render, o.hide_viewport = hr, hv
        scene.view_settings.exposure = orig_exposure
        for node, val in orig_world_strengths:
            node.inputs[1].default_value = val
        for sock, val in orig_bg_emissives:
            sock.default_value = val

    scene.camera = orig_cam
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = orig_res
    scene.render.filepath = orig_fp
    scene.render.image_settings.file_format = orig_fmt
    bpy.context.view_layer.update()
    print("\n[시나리오 4 전체 완료]")