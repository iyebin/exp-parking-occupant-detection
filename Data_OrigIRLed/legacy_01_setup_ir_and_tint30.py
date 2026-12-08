"""
[Legacy / Original] 1단계: 30% 썬팅 + 880W 보라색 IR 조명 + 컴포지터 Glare 환경 세팅
--------------------------------------------------------------------------------
- 용도: 초기 코나(Kona) / 아이오닉6(Ioniq 6) 프로토타입 합성 데이터 환경 구축용
- 특징: 물리 복사측정 환산 이전의 시각적 연출(Visual Tuning) 기반 설정값 보존본
  * 썬팅 투과율: 카메라 시선 30% / 실내 IR 광선 88% (비대칭 Is Camera Ray 분기)
  * 외부 IR 스포트라이트: 880W, 84°, 보라색 RGB(0.74, 0.42, 1.00), 노출 +0.55 EV
  * 유리 미세 먼지 산란(DUST_SCALE=140.0) 및 컴포지터 보라빛 Glare 강화
"""

import math
import bpy
from mathutils import Vector

# ==========================================
# [설정 영역] F12로 확인 후 필요 시 숫자만 미세 조정
# ==========================================
# 1) 썬팅 30% 세팅
TINT_TRANSMITTANCE = 0.30   # 카메라 시선 30% 썬팅 투과율
IR_SHADOW_TRANS    = 0.88   # 실내로 들어가는 IR 광선 투과 보정 (비대칭)
GLASS_DOUBLE_SIDED = False  # 양면 메쉬로 실내가 너무 어두우면 True

# 2) 보라색 IR 스포트라이트 세팅 (초기 코나/아이오닉6 스타일)
IR_POWER_W      = 880.0                 # 원형 IR 빔과 실내 투과력 확보 (시각적 튜닝값)
IR_COLOR        = (0.74, 0.42, 1.00)    # 벽·차체에서도 보라빛이 살아나는 채도
IR_SPOT_DEG     = 84.0                  # 원형 IR 조사 영역 각도
IR_SPOT_BLEND   = 0.48                  # 0.45~0.55: 손전등 느낌의 또렷한 원형 경계
LIGHT_Z_OFFSET  = 0.14                  # 조명 높이를 살짝 올려 유리창 먼지 반사 유도
EXPOSURE_EV     = 0.55

# 3) 유리 먼지 산란 & 컴포지터 보라빛 Glare 강화
DUST_SCALE      = 140.0
DUST_MAX_ROUGH  = 0.095
GLARE_THRESHOLD = 2.2
GLARE_STRENGTH  = 0.55
GLARE_TINT      = (0.80, 0.46, 1.00, 1.0)

CAR_FACING_SIGN = -1.0
# ==========================================

scene = bpy.context.scene
IGNORE_PREFIXES  = ("PG_", "ExitGuard_", "BG_")
GLASS_KEYWORDS   = ("glass", "window", "windshield", "windscreen", "tint", "vitre", "glaz")
EXCLUDE_MAT_KEYS = (
    "lamp", "light", "head", "tail", "fog", "mirror", "chrome",
    "metal", "brake", "led", "signal", "emblem", "logo", "pg_",
)


def has_armature_ancestor(obj):
    p = obj.parent
    while p:
        if p.type == 'ARMATURE':
            return True
        p = p.parent
    return False


def get_car_bbox():
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in scene.objects:
        if o.type != 'MESH' or not o.data or len(o.data.vertices) == 0:
            continue
        if has_armature_ancestor(o) or o.name.startswith(IGNORE_PREFIXES) or o.hide_viewport:
            continue
        eo = o.evaluated_get(deps)
        mw = eo.matrix_world
        pts.extend([mw @ Vector(b) for b in eo.bound_box])
    if not pts:
        raise RuntimeError("차량 메쉬를 찾지 못했습니다.")
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def is_car_window_material(mat):
    if not mat:
        return False
    low = mat.name.lower()
    if any(ex in low for ex in EXCLUDE_MAT_KEYS):
        return False
    if any(kw in low for kw in GLASS_KEYWORDS):
        return True
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type in ('BSDF_GLASS', 'BSDF_TRANSPARENT'):
                return True
            if node.type == 'BSDF_PRINCIPLED':
                tr = node.inputs.get("Transmission Weight") or node.inputs.get("Transmission")
                al = node.inputs.get("Alpha")
                if (tr and not tr.is_linked and tr.default_value > 0.35) or (
                    al and not al.is_linked and al.default_value < 0.85
                ):
                    return True
    return False


def apply_30_tint_shader(mat):
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = 'BLENDED'

    eff_cam_t = math.sqrt(TINT_TRANSMITTANCE) if GLASS_DOUBLE_SIDED else TINT_TRANSMITTANCE
    eff_shd_t = math.sqrt(IR_SHADOW_TRANS)    if GLASS_DOUBLE_SIDED else IR_SHADOW_TRANS

    n, l = mat.node_tree.nodes, mat.node_tree.links
    n.clear()

    out      = n.new("ShaderNodeOutputMaterial")
    lp       = n.new("ShaderNodeLightPath")
    trans_c  = n.new("ShaderNodeBsdfTransparent")  # 카메라 시선 30% 투과
    trans_s  = n.new("ShaderNodeBsdfTransparent")  # IR 광선 실내 투과 (88%)
    glossy   = n.new("ShaderNodeBsdfGlossy")       # 유리 반사 + 미세 먼지 산란
    lw       = n.new("ShaderNodeLayerWeight")
    coord    = n.new("ShaderNodeTexCoord")
    noise    = n.new("ShaderNodeTexNoise")
    rmap_r   = n.new("ShaderNodeMapRange")
    rmap_ref = n.new("ShaderNodeMapRange")
    mix_cam  = n.new("ShaderNodeMixShader")
    mix_shd  = n.new("ShaderNodeMixShader")

    trans_c.inputs["Color"].default_value = (eff_cam_t * 0.96, eff_cam_t * 0.98, eff_cam_t * 1.00, 1.0)
    trans_s.inputs["Color"].default_value = (eff_shd_t, eff_shd_t, eff_shd_t, 1.0)

    noise.inputs["Scale"].default_value     = DUST_SCALE
    noise.inputs["Detail"].default_value    = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    rmap_r.inputs["From Min"].default_value = 0.38
    rmap_r.inputs["From Max"].default_value = 0.76
    rmap_r.inputs["To Min"].default_value   = 0.008
    rmap_r.inputs["To Max"].default_value   = DUST_MAX_ROUGH

    glossy.inputs["Color"].default_value = (0.94, 0.84, 1.0, 1.0)

    lw.inputs["Blend"].default_value          = 0.16
    rmap_ref.inputs["From Min"].default_value = 0.0
    rmap_ref.inputs["From Max"].default_value = 1.0
    rmap_ref.inputs["To Min"].default_value   = 0.05
    rmap_ref.inputs["To Max"].default_value   = 0.26

    l.new(coord.outputs["Object"], noise.inputs["Vector"])
    l.new(noise.outputs["Fac"], rmap_r.inputs["Value"])
    l.new(rmap_r.outputs["Result"], glossy.inputs["Roughness"])

    l.new(lw.outputs["Fresnel"], rmap_ref.inputs["Value"])
    l.new(rmap_ref.outputs["Result"], mix_cam.inputs["Fac"])
    l.new(trans_c.outputs["BSDF"], mix_cam.inputs[1])
    l.new(glossy.outputs["BSDF"], mix_cam.inputs[2])

    l.new(lp.outputs["Is Camera Ray"], mix_shd.inputs["Fac"])
    l.new(trans_s.outputs["BSDF"], mix_shd.inputs[1])
    l.new(mix_cam.outputs["Shader"], mix_shd.inputs[2])
    l.new(mix_shd.outputs["Shader"], out.inputs["Surface"])


def set_glare_param(node, attr_name, input_names, val):
    for inp_name in input_names:
        s = node.inputs.get(inp_name)
        if s is not None:
            try:
                s.default_value = val
                return
            except Exception:
                pass
    if attr_name and hasattr(node, attr_name):
        try:
            setattr(node, attr_name, val)
        except Exception:
            pass


def main():
    # 1. 차량 내부 조명 제거
    removed_lights = []
    cabin_col = bpy.data.collections.get("ExitGuard_Cabin_Lights")
    if cabin_col:
        for obj in list(cabin_col.objects):
            removed_lights.append(obj.name)
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data and data.users == 0:
                bpy.data.lights.remove(data)
        bpy.data.collections.remove(cabin_col)

    for lname in ("Cabin_Light_Row1", "Cabin_Light_Row2"):
        obj = bpy.data.objects.get(lname)
        if obj:
            removed_lights.append(obj.name)
            bpy.data.objects.remove(obj, do_unlink=True)

    print(f"[실내 조명 제거 완료] 삭제됨: {removed_lights if removed_lights else '없음'}")

    # 2. 유리 재질 30% 썬팅 적용
    car_mats = set()
    for o in scene.objects:
        if o.type == 'MESH' and not has_armature_ancestor(o) and not o.name.startswith(IGNORE_PREFIXES):
            for m in o.data.materials:
                if m:
                    car_mats.add(m)

    tinted_names = []
    for mat in car_mats:
        if is_car_window_material(mat):
            apply_30_tint_shader(mat)
            tinted_names.append(mat.name)

    print(f"[30% 썬팅 적용 완료] {len(tinted_names)}개 재질: {tinted_names}")

    # 3. 좌·우 IR 스포트라이트 보라빛·조사각·위치 세팅
    car_min, car_max = get_car_bbox()
    car_l  = car_max.y - car_min.y
    car_h  = car_max.z - car_min.z
    car_cx = (car_min.x + car_max.x) / 2.0

    target_y = (car_min.y + car_l * 0.54) if CAR_FACING_SIGN < 0 else (car_max.y - car_l * 0.54)
    window_target = Vector((car_cx, target_y, car_min.z + car_h * 0.66))

    for side in ("L", "R"):
        cam_obj = bpy.data.objects.get(f"NoIR_Side_{side}")
        l_obj   = bpy.data.objects.get(f"IR_Side_{side}")
        if not l_obj or l_obj.type != 'LIGHT':
            continue

        l_obj.data.energy           = IR_POWER_W
        l_obj.data.color            = IR_COLOR
        l_obj.data.spot_size        = math.radians(IR_SPOT_DEG)
        l_obj.data.spot_blend       = IR_SPOT_BLEND
        l_obj.data.shadow_soft_size = 0.14

        if cam_obj:
            l_obj.location = cam_obj.location + Vector((0.0, 0.05, LIGHT_Z_OFFSET))
            l_obj.rotation_euler = (window_target - l_obj.location).to_track_quat('-Z', 'Y').to_euler()

    scene.view_settings.exposure = EXPOSURE_EV

    # 4. 컴포지터 보라빛 Glare 강화 (Blender 4.x / 5.x 호환)
    tree = getattr(scene, "compositing_node_group", None) or getattr(scene, "node_tree", None)
    if tree:
        for node in tree.nodes:
            if node.type == 'GLARE':
                set_glare_param(node, "threshold", ("Threshold",), GLARE_THRESHOLD)
                set_glare_param(node, None,        ("Strength",),  GLARE_STRENGTH)
                set_glare_param(node, None,        ("Tint",),      GLARE_TINT)
                print("[컴포지터 업데이트] 보라빛 Glare 강화 완료")

    bpy.context.view_layer.update()
    print(f"[완료] 썬팅 30% | 실내등 제거 | IR={IR_POWER_W}W, 각도={IR_SPOT_DEG}°, 보라색={IR_COLOR}")


if __name__ == "__main__":
    main()
