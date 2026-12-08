import os
import math
import random
import bpy
import numpy as np
from mathutils import Euler, Vector

# ==========================================
# [시나리오 1] 빈 차량(0명, Negative Sample) 촬영 — 확정 물리 스펙 적용
# ==========================================
OUTPUT_DIR  = r"C:\Users\user\Desktop\kona_s1_empty"
FILE_PREFIX = "kona_s1_empty"

RES_X, RES_Y = 640, 192
COUNT_PAIRS  = 5            # 좌·우 1쌍 x 5회 = 총 10장 (최소 검증=1 -> 2장, 확장=10 -> 20장)
SIDES_ORDER  = ["R", "L"]   # 오른쪽 -> 왼쪽 번갈아 촬영

SAVE_YOLO_LABELS = True
CLASS_NAMES      = ["person"]
IMAGE_FORMAT     = 'PNG'    # 'PNG' 또는 'JPEG'
SKIP_EXISTING    = False
RANDOM_SEED      = 20261207

# ------------------------------------------
# [확정 물리 환경설정값 — 고정]
# ------------------------------------------
# 1. 유리 광학 (15% 열차단 세라믹 필름, 입사·출사 대칭 -> 왕복 12.25%)
TINT_850NM_TRANS = 0.35
GLASS_IOR        = 1.52

# 2. 카메라 노출 & 암실 환경광
EXPOSURE_EV       = 4.9
WORLD_BG_STRENGTH = 0.0001
BG_EMISSIVE_MULT  = 0.01

# 3. 울트라K 8IR 투광기 (17W * 30% = 5.1W, 90° -> Cycles 환산 ≈ 34.82W)
IR_NOIR_RGB  = (0.88, 0.55, 1.00)
UK_PHI_W     = 5.1
UK_BEAM_DEG  = 90.0
UK_BLEND     = 0.45
UK_RADIUS_M  = 0.06
UK_UP_M      = 0.45
UK_FWD_M     = 0.50
UK_INWARD_M  = 0.15

# ------------------------------------------
# [3D 미세 지터 & 2D 후처리 증강 (중복 컷 방지)]
# ------------------------------------------
APPLY_3D_JITTER  = True
CAM_LOC_JITTER   = (0.008, 0.008, 0.006)  # 카메라 위치 변동 (0.6~0.8cm)
CAM_ROT_JITTER   = (0.4, 0.4, 0.4)        # 카메라 각도 변동 (0.4도)
LIGHT_LOC_JITTER = (0.05, 0.05, 0.03)     # IR 투광기 위치 변동 (3~5cm)
LIGHT_ROT_JITTER = (2.0, 2.0, 2.0)        # IR 투광기 각도 변동 (2도)
LIGHT_POWER_MULT = (0.88, 1.12)           # IR 투광기 출력 변동 배율
WORLD_STR_MULT   = (0.80, 1.20)           # 암실 배경광 미세 변동

APPLY_2D_AUG       = True                 # 순수 원본만 원하면 False
AUG_BRIGHTNESS     = (-0.04, 0.04)
AUG_CONTRAST       = (0.94, 1.08)
AUG_NOISE_STD      = (0.004, 0.012)
AUG_GLARE_THRESH   = 0.80
AUG_GLARE_STRENGTH = (0.08, 0.22)

KEEP_ULTRAK_SETUP  = True
# ==========================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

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

def box_blur_2d(img, radius=8):
    if radius <= 0:
        return img
    k = 2 * radius + 1
    pad_x = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    cs_x = np.pad(np.cumsum(pad_x, axis=1), ((0, 0), (1, 0), (0, 0)), mode='constant')
    blur_x = (cs_x[:, k:, :] - cs_x[:, :-k, :]) / k
    pad_y = np.pad(blur_x, ((radius, radius), (0, 0), (0, 0)), mode='edge')
    cs_y = np.pad(np.cumsum(pad_y, axis=0), ((1, 0), (0, 0), (0, 0)), mode='constant')
    return (cs_y[k:, :, :] - cs_y[:-k, :, :]) / k

def apply_augmentations_to_file(filepath):
    img = bpy.data.images.load(filepath, check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        pixels = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        rgb = pixels[:, :, :3]

        glare_strength = random.uniform(*AUG_GLARE_STRENGTH)
        bright_mask = np.clip((rgb - AUG_GLARE_THRESH) / max(1e-5, 1.0 - AUG_GLARE_THRESH), 0.0, 1.0)
        glow = box_blur_2d(bright_mask, radius=random.randint(5, 10))
        glow = box_blur_2d(glow, radius=random.randint(5, 10))
        rgb = rgb + glow * glare_strength

        contrast   = random.uniform(*AUG_CONTRAST)
        brightness = random.uniform(*AUG_BRIGHTNESS)
        rgb = (rgb - 0.5) * contrast + 0.5 + brightness

        noise_std = random.uniform(*AUG_NOISE_STD)
        rgb = rgb + np.random.normal(0.0, noise_std, rgb.shape).astype(np.float32)

        pixels[:, :, :3] = np.clip(rgb, 0.0, 1.0)
        img.pixels.foreach_set(pixels.ravel())
        img.filepath_raw = filepath
        img.file_format = IMAGE_FORMAT
        img.save()
    finally:
        bpy.data.images.remove(img)

def jitter_transform_euler(obj, base_loc, base_eul, loc_range, rot_deg_range):
    dx = random.uniform(-loc_range[0], loc_range[0])
    dy = random.uniform(-loc_range[1], loc_range[1])
    dz = random.uniform(-loc_range[2], loc_range[2])
    obj.location = base_loc + Vector((dx, dy, dz))

    rx = math.radians(random.uniform(-rot_deg_range[0], rot_deg_range[0]))
    ry = math.radians(random.uniform(-rot_deg_range[1], rot_deg_range[1]))
    rz = math.radians(random.uniform(-rot_deg_range[2], rot_deg_range[2]))
    obj.rotation_mode = base_eul.order
    obj.rotation_euler = Euler((base_eul.x + rx, base_eul.y + ry, base_eul.z + rz), base_eul.order)

# 1. 차량 바운딩박스 계산 + 15% 썬팅 물리 쉐이더 적용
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

# 2. 카메라 & 울트라K 8IR 투광기 세팅 (회전은 XYZ Euler로 통일하여 지터 호환)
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

# 3. 환경광 및 기타 조명 암실 처리 (재실행 시 누적 감쇠 방지)
other_lights = [o for o in scene.objects if o.type == 'LIGHT' and o not in lights.values()]
orig_other_lights_vis = {o: (o.hide_render, o.hide_viewport) for o in other_lights}
for o in other_lights:
    o.hide_render = True
    o.hide_viewport = True

world_bg_nodes = []
orig_world_strengths = []
if scene.world and getattr(scene.world, "node_tree", None):
    for node in scene.world.node_tree.nodes:
        if node.type == 'BACKGROUND':
            orig_world_strengths.append((node, node.inputs[1].default_value))
            node.inputs[1].default_value = WORLD_BG_STRENGTH
            world_bg_nodes.append(node)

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

# 4. 출력 폴더 준비
img_dir = os.path.join(OUTPUT_DIR, "images")
lbl_dir = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(img_dir, exist_ok=True)
if SAVE_YOLO_LABELS:
    os.makedirs(lbl_dir, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(CLASS_NAMES) + "\n")

# 5. 모든 탑승자 숨김 (빈 차량) + 원본 백업
all_rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE']
all_rig_objs = list(dict.fromkeys(
    all_rigs + [ch for r in all_rigs for ch in r.children_recursive]
))
orig_rig_vis = {o: (o.hide_render, o.hide_viewport) for o in all_rig_objs}
for o in all_rig_objs:
    o.hide_render = True
    o.hide_viewport = True

base_cam_tf   = {s: (c.location.copy(), c.rotation_euler.copy(), c.rotation_mode) for s, c in cams.items()}
base_light_tf = {s: (l.location.copy(), l.rotation_euler.copy()) for s, l in lights.items()}

orig_exposure = scene.view_settings.exposure
orig_cam      = scene.camera
orig_res      = (scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage)
orig_fp       = scene.render.filepath
orig_fmt      = scene.render.image_settings.file_format

ext = ".jpg" if IMAGE_FORMAT == 'JPEG' else ".png"
scene.render.image_settings.file_format = IMAGE_FORMAT
if IMAGE_FORMAT == 'JPEG':
    scene.render.image_settings.quality = 95

scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.resolution_percentage = 100
scene.view_settings.exposure = EXPOSURE_EV

total_renders = COUNT_PAIRS * len(SIDES_ORDER)
done_count = 0

print("=" * 68)
print(f"[시나리오 1: 빈 차량 촬영 시작] 총 {total_renders}장 ({RES_X}x{RES_Y}) | Power={UK_BLENDER_W:.2f}W | EV={EXPOSURE_EV:+.1f}")
print(f"  저장 경로: {OUTPUT_DIR}")
print("=" * 68)

try:
    for num in range(1, COUNT_PAIRS + 1):
        for side in SIDES_ORDER:
            done_count += 1
            stem = f"{FILE_PREFIX}_{side}_{num:03d}"
            img_path = os.path.join(img_dir, stem + ext)
            lbl_path = os.path.join(lbl_dir, stem + ".txt")

            if SKIP_EXISTING and os.path.isfile(img_path):
                print(f"[{done_count}/{total_renders}] 건너뜀(이미 존재): {stem}{ext}")
                continue

            scene.camera = cams[side]
            for s, l_obj in lights.items():
                is_on = (s == side)
                l_obj.hide_render = not is_on
                l_obj.hide_viewport = not is_on

            if APPLY_3D_JITTER:
                jitter_transform_euler(cams[side], base_cam_tf[side][0], base_cam_tf[side][1], CAM_LOC_JITTER, CAM_ROT_JITTER)
                jitter_transform_euler(lights[side], base_light_tf[side][0], base_light_tf[side][1], LIGHT_LOC_JITTER, LIGHT_ROT_JITTER)
                lights[side].data.energy = UK_BLENDER_W * random.uniform(*LIGHT_POWER_MULT)
                for node in world_bg_nodes:
                    node.inputs[1].default_value = WORLD_BG_STRENGTH * random.uniform(*WORLD_STR_MULT)

            bpy.context.view_layer.update()

            # 빈 차량 YOLO 라벨(빈 텍스트 파일) 저장
            if SAVE_YOLO_LABELS:
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("")

            scene.render.filepath = img_path
            bpy.ops.render.render(write_still=True)

            if APPLY_2D_AUG:
                apply_augmentations_to_file(img_path)

            print(f"[{done_count}/{total_renders}] 저장 완료 ({side}): {stem}{ext}")

finally:
    for o, (hr, hv) in orig_rig_vis.items():
        o.hide_render, o.hide_viewport = hr, hv
    for s, (loc, eul, mode) in base_cam_tf.items():
        cams[s].location = loc
        cams[s].rotation_mode = mode
        cams[s].rotation_euler = eul
    for s, (loc, eul) in base_light_tf.items():
        lights[s].location = loc
        lights[s].rotation_mode = 'XYZ'
        lights[s].rotation_euler = eul
        lights[s].data.energy = UK_BLENDER_W
    for node in world_bg_nodes:
        node.inputs[1].default_value = WORLD_BG_STRENGTH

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
    print(f"[시나리오 1 완료] 총 {total_renders}장 저장 완료 -> {OUTPUT_DIR}")