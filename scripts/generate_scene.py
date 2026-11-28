"""
generate_scene.py
==================
Blender icinde calisir:

    blender --background --python scripts/generate_scene.py -- --count N --scenario mix

Ne yapar:
1. Bos bir sahne kurar (gokyuzu + zemin + isik)
2. Bir drone modelini rastgele konum/aciya yerlestirir
3. Kamerayi secilen SENARYOYA gore konumlandirir (yakin/uzak)
4. RGB veya Termal render alir
5. Drone'un 2D kutusunu hesaplayip YOLO etiketi yazar

v5b:
- THERMAL_MAP mesh VEYA materyal adina bakar (5 model destegi)
- --model dosya.glb ile belirli modeli zorlama
- --tag isim ile dosya adina etiket ekleme
- Model normalizasyonu (merkez + gercek boyut)
- Negatif ornek destegi (--no-drone 1)

v6:
- --distractors 1: termal sahnelere celdirici (kus, ucak, helikopter...) ekler,
  etiket yazilmaz. Kod: distractors.py (ayni klasorde olmali).
- --seed N: sabit tohum. Celdiriciler AYRI bir rastgele uretec kullanir; ayni
  seed ile --distractors 0 ve 1 calisinca drone/kamera birebir ayni (ikiz render).
- --dist-prob: drone'lu sahnelerin kacinda celdirici olsun (varsayilan 0.5).
  Negatif sahnelerde (--no-drone 1) celdirici her zaman var.
- --dist-max: sahne basina en fazla celdirici (varsayilan 3)
- --out klasor: cikti klasoru (proje kokune gore), varsayilan outputs
- Termal negatifler 'thermal_neg_...' adiyla yazilir.
- Kamera 20 km'ye kadar gorur, termal zemin 4 km.
- Termal modda her karede kullanilmayan veri temizlenir (bellek sismesin).
- Etiket kutusu render'dan ONCE hesaplanir (celdirici drone'u ortmesin diye).

v6.1 (HATA DUZELTMESI):
- Eskiden drone her zaman yer seviyesindeydi (z=0, yarisi zemine gomulu) ve
  kamera cogunlukla yukaridan bakiyordu -> drone hep zeminin onunde goruluyordu.
  'drone_altitude' ayari tanimliydi ama hic kullanilmiyordu (silindi).
- TERMAL modda kamera artik YERDE (0.5-2 m) ve YUKARI bakiyor (yerden-havaya):
  sahnelerin %80'inde drone gokyuzu onunde (3-46 derece yukari),
  %20'sinde ufuk cizgisinde / zemin onunde (-2..+3 derece).
  Uzaklik araliklari eskisiyle ayni -> drone piksel boyu degismedi.
- RGB modu DEGISMEDI.
- Termal modda her kare icin scene_log_<prefix>.csv yazilir
  (uzaklik, bakis acisi, ufukta mi, kamera yuksekligi).

v6.2: "drone gorunmuyor" satirina sebep ve piksel olcusu eklendi (teshis).

v6.3 (ETIKET KURALI):
- Eskiden kutunun hem eni hem boyu >= 3 px olmaliydi. Uzak ve yandan gorulen
  drone'lar (or. 5x3 px) gorunur oldugu halde etiketsiz kaliyordu (~%5).
  Artik UZUN kenar >= 3 px yeterli.
- Drone kadrajda ama etiketlenemiyorsa (uzun kenar < 3 px veya %30'dan azi
  gorunur) sahne ATLANIR: render alinmaz, dosya yazilmaz. Ikiz setlerde ayni
  sahneler atlanir (karar sadece drone/kamera akisina bagli).
"""

import bpy
import sys
import random
import math
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import distractors  # noqa: E402

# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
IMG_DIR = os.path.join(OUTPUT_DIR, "images")
LABEL_DIR = os.path.join(OUTPUT_DIR, "labels")
RENDER_RES = (640, 640)
DRONE_CLASS_ID = 0

# bbox filtre esikleri
MIN_VISIBLE_RATIO = 0.3   # kutunun en az bu kadari kadraj icinde olmali
MIN_BOX_SIZE = 0.005      # ~3 piksel; kutunun UZUN kenari bundan kucukse etiketlenmez
# v6.3: drone kadrajda ama etiketlenemiyorsa (cok kucuk / az gorunur) sahne ATLANIR,
# render alinmaz. Boylece "gorunur ama etiketsiz drone" egitime girmez.
SKIP_REASONS = ("cok_kucuk", "az_gorunur")

CAM_CLIP_START = 0.5      # metre
CAM_CLIP_END = 20000.0    # metre — uzak ucaklar gorunsun diye (Blender varsayilani 100)
GROUND_SIZE_THERMAL = 4000

# ---------------------------------------------------------------------------
# TERMAL YERDEN-HAVAYA GEOMETRI (v6.1)
# ---------------------------------------------------------------------------
THERMAL_CAM_HEIGHT = (0.5, 2.0)       # kamera yerden yuksekligi, m (tripod / el)
THERMAL_ELEV_SKY = (0.05, 0.80)       # kameradan drone'a bakis acisi, radyan (~3..46 derece): arka plan gokyuzu
THERMAL_ELEV_HORIZON = (-0.03, 0.05)  # ~-2..+3 derece: drone ufuk cizgisinde / zemin onunde
THERMAL_HORIZON_PROB = 0.20           # sahnelerin bu kadari ufuk sahnesi
THERMAL_MIN_ALT = 0.5                 # drone yerden en az bu kadar yukarida, m

# ---------------------------------------------------------------------------
# SENARYO PRESET'LERI
# (RGB: kamera drone'un etrafinda kuresel konumda. Termal: yukaridaki
#  yerden-havaya geometri; sadece cam_distance ve target_offset kullanilir.)
# ---------------------------------------------------------------------------
SCENARIOS = {
    "standard": {
        "cam_distance": (4.0, 9.0),
        "cam_elevation": (-0.25, 0.55),
        "target_offset": 0.12,
    },
    "long_range": {
        "cam_distance": (15.0, 60.0),
        "cam_elevation": (-0.05, 0.35),
        "target_offset": 0.18,
    },
}

# ---------------------------------------------------------------------------
# MODEL BOYUTLARI (metre, en genis olcu — pervane dahil)
# ---------------------------------------------------------------------------
MODEL_TARGET_SIZE = {
    "quadcopter_drone.glb":  0.50,
    "dji_fpv_combo.glb":     0.35,
    "dji_mavic_3.glb":       0.45,
    "dji_phantom_4.glb":     0.40,
    "fpv_racing_drone.glb":  0.30,
}
DEFAULT_TARGET_SIZE = 0.40

# ---------------------------------------------------------------------------
# TERMAL HARİTA (mesh VEYA materyal adi -> Sicaklik) 0=soguk, 1=sicak
# Ilk eslesen kazanir — ozel anahtarlar listede one yazilir.
# ---------------------------------------------------------------------------
THERMAL_MAP = [
    # --- DJI FPV combo (materyal adlari, Cince) ---
    ("jiangye",     0.06),  # pervane
    ("jibi",        0.90),  # kol — motorlar kolda, sicak
    ("neibu",       0.85),  # ic aksam
    ("jishen",      0.45),  # govde
    ("boli",        0.12),  # cam
    ("stingray",    0.45),  # govde kaplama

    # --- FPV racing (materyal adlari) ---
    ("mocor",       1.00),  # Mocor_and_caps = motorlar
    ("motherboard", 0.85),
    ("cpu",         0.85),
    ("battery",     0.80),
    ("receiver",    0.65),
    ("wire",        0.55),  # "red"/"black" anahtarlarindan ONCE olmali
    ("antena",      0.30),
    ("camera_lens", 0.14),

    # --- DJI Phantom 4 (renk bazli materyaller — GORSEL DOGRULAMA SART) ---
    ("metall",      0.95),  # 4 adet Metall mesh = muhtemel 4 motor
    ("hole",        0.50),
    ("bolt",        0.40),
    ("main_white",  0.35),
    ("white",       0.33),
    ("grey",        0.30),
    ("green",       0.35),
    ("red",         0.35),
    ("black",       0.30),
    ("phong1",      0.15),
    ("blinn4",      0.25),
    ("lambert1",    0.20),

    # --- Eski beyaz quadcopter (mesh adlari) ---
    ("rotor",        1.00),
    ("diod",         0.85),
    ("quadrocopter", 0.30),
    ("sidepart",     0.26),
    ("cam",          0.22),
    ("lens",         0.14),
    ("glass",        0.12),
    ("leg",          0.10),
    ("propeller",    0.06),
]

MODEL_DEFAULT_HEAT = {
    "dji_mavic_3.glb": 0.40,   # tum materyaller "material_0" — bilgi yok
}
DEFAULT_HEAT = 0.20


def get_arg(flag, default):
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    if flag in argv:
        idx = argv.index(flag)
        return argv[idx + 1]
    return default

def pick_scenario(mode):
    if mode == "mix":
        return random.choice(list(SCENARIOS.keys()))
    if mode not in SCENARIOS:
        raise ValueError(f"Bilinmeyen senaryo: {mode}. Secenekler: {list(SCENARIOS)} veya 'mix'")
    return mode

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

# --- RGB SAHNE KURULUMU ---
HDRI_DIR = os.path.join(PROJECT_DIR, "assets", "hdri")

def setup_world():
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdris = ([f for f in os.listdir(HDRI_DIR)
              if f.lower().endswith((".hdr", ".exr"))]
             if os.path.isdir(HDRI_DIR) else [])

    if hdris:
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(
            os.path.join(HDRI_DIR, random.choice(hdris)), check_existing=True)
        texco = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value[2] = random.uniform(0, math.pi * 2)
        nt.links.new(texco.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = random.uniform(0.6, 1.3)
        return True
    else:
        sky_type = random.choice(["clear", "overcast", "dusk"])
        if sky_type == "clear":
            color = (random.uniform(0.25, 0.5), random.uniform(0.5, 0.75), random.uniform(0.85, 1.0), 1.0)
            strength = random.uniform(0.8, 1.4)
        elif sky_type == "overcast":
            g = random.uniform(0.5, 0.85)
            color = (g, g, g * random.uniform(0.98, 1.05), 1.0)
            strength = random.uniform(0.5, 1.0)
        else:  # dusk
            color = (random.uniform(0.6, 0.9), random.uniform(0.3, 0.5), random.uniform(0.3, 0.6), 1.0)
            strength = random.uniform(0.3, 0.6)

        bg.inputs["Color"].default_value = color
        bg.inputs["Strength"].default_value = strength
        return False

def add_sun():
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 10))
    sun = bpy.context.object
    sun.rotation_euler = (
        random.uniform(0.3, 1.2),
        random.uniform(-0.5, 0.5),
        random.uniform(0, math.pi * 2),
    )
    sun.data.energy = random.uniform(2.5, 7.0)

def add_ground():
    """RGB icin yapay zemin iptal edildi (HDRI kullaniliyor)"""
    pass

# --- TERMAL SAHNE KURULUMU ---
def apply_thermal_materials(drone, model_fname=""):
    """Mesh VEYA materyal adina gore gri emission atar."""
    default_heat = MODEL_DEFAULT_HEAT.get(model_fname.lower(), DEFAULT_HEAT)

    for obj in [drone] + list(drone.children_recursive):
        if obj.type != "MESH":
            continue

        names = obj.name.lower()
        for m in obj.data.materials:
            if m:
                names += " " + m.name.lower()

        heat = default_heat
        for key, val in THERMAL_MAP:
            if key in names:
                heat = val
                break

        heat = min(1.0, heat * random.uniform(0.85, 1.15))  # sensor sapmasi

        mat = bpy.data.materials.new(f"thermal_{obj.name}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (heat, heat, heat, 1.0)
        em.inputs["Strength"].default_value = 3.0 if heat >= 0.85 else 1.0

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

        obj.data.materials.clear()
        obj.data.materials.append(mat)

def setup_world_thermal():
    """Soguk gokyuzu: zifiri karanliga yakin."""
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    g = random.uniform(0.0, 0.03)
    bg.inputs["Color"].default_value = (g, g, g, 1.0)
    bg.inputs["Strength"].default_value = 1.0

def add_ground_thermal():
    """Zemin gokyuzunden ilik: koyu gri emission."""
    bpy.ops.mesh.primitive_plane_add(size=GROUND_SIZE_THERMAL, location=(0, 0, 0))
    ground = bpy.context.object
    ground.name = "ground"

    mat = bpy.data.materials.new("ground_thermal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    em = nt.nodes.new("ShaderNodeEmission")
    g = random.uniform(0.04, 0.12)
    em.inputs["Color"].default_value = (g, g, g, 1.0)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    ground.data.materials.append(mat)

# --- DRONE VE KAMERA ---
def mesh_bounds(root):
    """root + tum cocuk mesh'lerin dunya-uzayi kutusu: (merkez, en_buyuk_kenar)."""
    from mathutils import Vector
    bpy.context.view_layer.update()
    xs, ys, zs = [], [], []
    for obj in [root] + list(root.children_recursive):
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            xs.append(w.x); ys.append(w.y); zs.append(w.z)
    if not xs:
        return None, 0.0
    center = Vector(((max(xs) + min(xs)) / 2,
                     (max(ys) + min(ys)) / 2,
                     (max(zs) + min(zs)) / 2))
    size = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    return center, size


def normalize_drone(root, fname):
    """Modeli pivot empty'e baglar, gercek merkezine alir, hedef boyuta olcekler."""
    center, size = mesh_bounds(root)
    if center is None or size <= 0:
        return root

    bpy.ops.object.empty_add(location=center)
    pivot = bpy.context.object
    pivot.name = "drone_pivot"
    root.parent = pivot
    root.matrix_parent_inverse = pivot.matrix_world.inverted()

    target = MODEL_TARGET_SIZE.get(fname.lower(), DEFAULT_TARGET_SIZE)
    f = target / size
    pivot.scale = (f, f, f)
    pivot.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    return pivot


def load_or_placeholder_drone():
    models_dir = os.path.join(PROJECT_DIR, "models")
    candidates = ([f for f in os.listdir(models_dir)
                   if f.lower().endswith((".glb", ".fbx"))]
                  if os.path.isdir(models_dir) else [])

    if candidates:
        forced = get_arg("--model", "")
        fname = forced if forced in candidates else random.choice(candidates)
        bpy.types.Scene.last_model_fname = fname
        path = os.path.join(models_dir, fname)
        if fname.lower().endswith(".glb"):
            bpy.ops.import_scene.gltf(filepath=path)
        else:
            bpy.ops.import_scene.fbx(filepath=path)

        roots = [o for o in bpy.context.selected_objects if o.parent is None]
        root = roots[0] if roots else bpy.context.selected_objects[0]
        return normalize_drone(root, fname)

    bpy.types.Scene.last_model_fname = ""
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0, 0, 0))
    body = bpy.context.object
    body.name = "drone_body"
    for i in range(4):
        angle = i * math.pi / 2 + math.pi / 4
        x, y = 0.4 * math.cos(angle), 0.4 * math.sin(angle)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.03, depth=0.5, location=(x, y, 0))
        arm = bpy.context.object
        arm.rotation_euler = (0, math.pi / 2, angle)
        arm.parent = body
        arm.matrix_parent_inverse = body.matrix_world.inverted()
    return body

def randomize_drone_pose(drone, scenario):
    drone.rotation_mode = "XYZ"
    base = drone.rotation_euler.copy()
    drone.rotation_euler = (
        base.x + random.uniform(-0.45, 0.45),
        base.y + random.uniform(-0.45, 0.45),
        base.z + random.uniform(0, math.pi * 2),
    )

def _add_camera(cam_loc, target, d, scenario):
    """Kamerayi cam_loc'a koyar, hedefe (kucuk rastgele kaymayla) cevirir."""
    from mathutils import Vector
    bpy.ops.object.camera_add(location=cam_loc)
    cam = bpy.context.object
    cam.data.clip_start = CAM_CLIP_START
    cam.data.clip_end = CAM_CLIP_END
    bpy.context.scene.camera = cam

    s = d * scenario["target_offset"]
    offset = Vector((
        random.uniform(-s, s),
        random.uniform(-s, s),
        random.uniform(-s * 0.7, s * 0.7),
    ))
    direction = (target.location + offset) - cam.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot_quat.to_euler()
    return cam

def setup_camera(target, scenario):
    """RGB: kamera hedefin etrafinda kuresel konumda (v5b ile ayni)."""
    from mathutils import Vector
    d = random.uniform(*scenario["cam_distance"])
    azimuth = random.uniform(0, math.pi * 2)
    elevation = random.uniform(*scenario["cam_elevation"])

    cam_loc = target.location + Vector((
        d * math.cos(elevation) * math.cos(azimuth),
        d * math.cos(elevation) * math.sin(azimuth),
        d * math.sin(elevation),
    ))
    cam_loc.z = max(cam_loc.z, 0.3)
    return _add_camera(cam_loc, target, d, scenario)

def setup_camera_thermal(target, scenario):
    """TERMAL yerden-havaya: kamera yerde, hedef yukarida.

    Hedefin (drone veya negatif sahnede bos nokta) yuksekligi bakis acisi ve
    uzakliktan cikar. Donus: (kamera, geometri bilgisi sozlugu).
    """
    from mathutils import Vector
    d = random.uniform(*scenario["cam_distance"])
    azimuth = random.uniform(0, math.pi * 2)
    cam_h = random.uniform(*THERMAL_CAM_HEIGHT)
    horizon = random.random() < THERMAL_HORIZON_PROB
    elev = random.uniform(*(THERMAL_ELEV_HORIZON if horizon else THERMAL_ELEV_SKY))

    target_z = max(THERMAL_MIN_ALT, cam_h + d * math.sin(elev))
    target.location = (0.0, 0.0, target_z)
    bpy.context.view_layer.update()

    cam_loc = Vector((
        d * math.cos(elev) * math.cos(azimuth),
        d * math.cos(elev) * math.sin(azimuth),
        cam_h,
    ))
    cam = _add_camera(cam_loc, target, d, scenario)
    geo = {"dist_m": round(d, 2), "elev_deg": round(math.degrees(elev), 1),
           "horizon": int(horizon), "cam_h_m": round(cam_h, 2),
           "target_z_m": round(target_z, 2)}
    return cam, geo

# --- DOSYA YAZMA İŞLEMLERİ ---
def render_image(index, prefix="drone"):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = RENDER_RES
    scene.render.filepath = os.path.join(IMG_DIR, f"{prefix}_{index:04d}.png")
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath

def compute_yolo_bbox(drone, cam, scene):
    """Donus: (bbox veya None, bilgi).

    bilgi['reason']: ok / arkada / kadraj_disi / az_gorunur / cok_kucuk
    bilgi['w_px'], bilgi['h_px']: kadraj icindeki kutu boyu (piksel)
    (v6.2: teshis bilgisi eklendi. v6.3: kucukluk kurali uzun kenara bakar.)
    """
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    bpy.context.view_layer.update()
    info = {"reason": "ok", "w_px": 0.0, "h_px": 0.0}

    objs = [drone] + list(drone.children_recursive)
    xs, ys, zs = [], [], []
    for obj in objs:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            world_co = obj.matrix_world @ Vector(corner)
            co2d = world_to_camera_view(scene, cam, world_co)
            xs.append(co2d.x)
            ys.append(1.0 - co2d.y)
            zs.append(co2d.z)

    if not xs or max(zs) <= 0:
        info["reason"] = "arkada"
        return None, info

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    cx_min, cx_max = max(0.0, x_min), min(1.0, x_max)
    cy_min, cy_max = max(0.0, y_min), min(1.0, y_max)
    if cx_max <= cx_min or cy_max <= cy_min:
        info["reason"] = "kadraj_disi"
        return None, info

    w, h = cx_max - cx_min, cy_max - cy_min
    info["w_px"] = round(w * RENDER_RES[0], 1)
    info["h_px"] = round(h * RENDER_RES[1], 1)

    full_area = (x_max - x_min) * (y_max - y_min)
    visible = (w * h) / max(full_area, 1e-9)
    if visible < MIN_VISIBLE_RATIO:
        info["reason"] = "az_gorunur"
        return None, info
    if max(w, h) < MIN_BOX_SIZE:
        info["reason"] = "cok_kucuk"
        return None, info

    x_c = (cx_min + cx_max) / 2
    y_c = (cy_min + cy_max) / 2
    return (DRONE_CLASS_ID, x_c, y_c, w, h), info

def write_label(index, bbox, prefix="drone"):
    cls, x, y, w, h = bbox
    path = os.path.join(LABEL_DIR, f"{prefix}_{index:04d}.txt")
    with open(path, "w") as f:
        f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

def write_empty_label(index, prefix="drone"):
    open(os.path.join(LABEL_DIR, f"{prefix}_{index:04d}.txt"), "w").close()

def log_distractors(log_path, fname, has_label, placed):
    new = not os.path.exists(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        if new:
            f.write("file,drone_label,n,distractors\n")
        items = ";".join(f"{t}:{px}px" for t, px in placed)
        f.write(f"{fname},{int(has_label)},{len(placed)},{items}\n")

SCENE_LOG_COLS = ["file", "scenario", "drone_label", "reason", "box_w_px", "box_h_px",
                  "dist_m", "elev_deg", "horizon", "cam_h_m", "target_z_m"]

def log_scene(log_path, fname, scen_name, has_label, geo):
    new = not os.path.exists(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        if new:
            f.write(",".join(SCENE_LOG_COLS) + "\n")
        row = {"file": fname, "scenario": scen_name, "drone_label": int(has_label), **geo}
        f.write(",".join(str(row[c]) for c in SCENE_LOG_COLS) + "\n")

# --- ANA DÖNGÜ ---
def main():
    global IMG_DIR, LABEL_DIR

    count = int(get_arg("--count", "5"))
    scenario_mode = get_arg("--scenario", "mix")
    mode = get_arg("--mode", "rgb")
    tag = get_arg("--tag", "")
    no_drone = get_arg("--no-drone", "0") == "1"
    seed = get_arg("--seed", "")
    use_dist = get_arg("--distractors", "0") == "1"
    dist_prob = float(get_arg("--dist-prob", "0.5"))
    dist_max = int(get_arg("--dist-max", "3"))
    out = get_arg("--out", "")

    if use_dist and mode != "thermal":
        raise SystemExit("Celdiriciler sadece --mode thermal ile calisir.")

    if out:
        base_out = out if os.path.isabs(out) else os.path.join(PROJECT_DIR, out)
        IMG_DIR = os.path.join(base_out, "images")
        LABEL_DIR = os.path.join(base_out, "labels")

    # Ana akis (drone/kamera/isik) global random'dan; celdiriciler AYRI uretecten.
    if seed != "":
        random.seed(int(seed))
        rng_d = random.Random(int(seed) + 99991)
    else:
        rng_d = random.Random()

    if mode == "thermal":
        prefix = "thermal_neg" if no_drone else "thermal"
    else:
        prefix = "negative" if no_drone else "drone"
    if tag:
        prefix = f"{prefix}_{tag}"

    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = RENDER_RES   # kutu hesabi render'dan once
    scene.render.resolution_percentage = 100

    vs = scene.view_settings
    vs.view_transform = "Standard" if mode == "thermal" else "AgX"
    vs.look = "None"

    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(LABEL_DIR, exist_ok=True)
    out_root = os.path.dirname(IMG_DIR)
    log_path = os.path.join(out_root, f"distractor_log_{prefix}.csv")
    scene_log_path = os.path.join(out_root, f"scene_log_{prefix}.csv")
    for p, active in ((log_path, use_dist), (scene_log_path, mode == "thermal")):
        if active and os.path.exists(p):
            os.remove(p)

    n_skipped = 0
    for i in range(count):
        scen_name = pick_scenario(scenario_mode)
        scen = SCENARIOS[scen_name]

        clear_scene()
        if mode == "thermal":
            bpy.data.orphans_purge(do_recursive=True)   # bellek sismesin

        if mode == "thermal":
            setup_world_thermal()
            add_ground_thermal()
        else:
            used_hdri = setup_world()
            add_sun()
            if not used_hdri:
                add_ground()

        if no_drone:
            if mode == "thermal":
                bpy.ops.object.empty_add(location=(0, 0, 0))   # yuksekligi setup_camera_thermal belirler
            else:
                bpy.ops.object.empty_add(location=(0, 0, random.uniform(1.5, 8.0)))
            drone = bpy.context.object   # kamera hedefi olarak sahte nokta
        else:
            drone = load_or_placeholder_drone()
            if mode == "thermal":
                fname = getattr(bpy.types.Scene, "last_model_fname", "")
                apply_thermal_materials(drone, fname)
            randomize_drone_pose(drone, scen)

        if mode == "thermal":
            cam, geo = setup_camera_thermal(drone, scen)
        else:
            cam, geo = setup_camera(drone, scen), None
        if no_drone:
            bbox, binfo = None, {"reason": "negatif", "w_px": 0.0, "h_px": 0.0}
        else:
            bbox, binfo = compute_yolo_bbox(drone, cam, scene)
        if geo is not None:
            geo = {**geo, "reason": binfo["reason"],
                   "box_w_px": binfo["w_px"], "box_h_px": binfo["h_px"]}

        gtxt = (f"  aci {geo['elev_deg']} derece{' (UFUK)' if geo['horizon'] else ''}"
                if geo else "")

        if not no_drone and binfo["reason"] in SKIP_REASONS:
            n_skipped += 1
            if geo is not None:
                log_scene(scene_log_path, f"ATLANDI_{i:04d}", scen_name, False, geo)
            print(f"[{i+1}/{count}] ({scen_name}) ATLANDI ({binfo['reason']}, "
                  f"{binfo['w_px']}x{binfo['h_px']}px) - drone gorunur ama etiketlenemez{gtxt}")
            continue

        placed = []
        if use_dist and (no_drone or rng_d.random() < dist_prob):
            placed = distractors.add_distractors(
                cam, scene, rng_d, n_max=dist_max,
                avoid_box=bbox, require_one=no_drone)

        render_image(i, prefix)
        img_name = f"{prefix}_{i:04d}.png"
        if use_dist:
            log_distractors(log_path, img_name, bbox is not None, placed)
        if geo is not None:
            log_scene(scene_log_path, img_name, scen_name, bbox is not None, geo)
        dtxt = f"  celdirici: {', '.join(t for t, _ in placed)}" if placed else ""

        if no_drone:
            write_empty_label(i, prefix)
            print(f"[{i+1}/{count}] ({scen_name}) NEGATIF sahne - bos etiket{gtxt}{dtxt}")
            continue

        if bbox is None:
            write_empty_label(i, prefix)
            print(f"[{i+1}/{count}] ({scen_name}) drone gorunmuyor "
                  f"({binfo['reason']}, {binfo['w_px']}x{binfo['h_px']}px) - bos etiket{gtxt}{dtxt}")
        else:
            write_label(i, bbox, prefix)
            _, _, _, w, h = bbox
            px = int(max(w, h) * RENDER_RES[0])
            print(f"[{i+1}/{count}] ({scen_name}) etiket ok - hedef ~{px}px{gtxt}{dtxt}")

    print(f"Bitti. Uretilen: {count - n_skipped}  Atlanan: {n_skipped}")
    print(f"Goruntuler: {IMG_DIR}  Etiketler: {LABEL_DIR}")

if __name__ == "__main__":
    main()