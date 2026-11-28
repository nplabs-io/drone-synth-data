"""
distractors.py
==============
Termal sahnelere CELDIRICI ekler: drone olmayan sicak/ilik hava nesneleri.
Etiket YAZILMAZ (model bunlara kutu cizerse egitimde ceza alir).
generate_scene.py tarafindan import edilir, Blender icinde calisir.

Turler (hepsi basit geometrik parcalardan kodla kurulur, indirilen model yok):
  kus, kus_suru, kucuk_ucak (%20 motorsuz = planor), yolcu_ucagi, helikopter,
  sicak_hava_balonu, parasut (yamac parasutu / paramotor),
  kucuk_nesne (parti balonu / poset / ucurtma), fuze

Rastgelelik SADECE disaridan verilen rng'den (random.Random) gelir.
Boylece --distractors 0 ve 1 ayni --seed ile calisinca drone/kamera birebir
ayni kalir; iki set arasindaki tek fark celdiriciler olur (ikiz render).

Eksen duzeni (tum yapicilarda): X ileri, Y sol, Z yukari.
"""

import math

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

RES = 640               # render cozunurlugu (generate_scene ile ayni)
MIN_PX = 2.0            # bundan kucuk gorunen celdirici anlamsiz, yeniden yerlestir
MIN_VISIBLE = 0.5       # celdiricinin en az yarisi kadrajda olmali
AVOID_MARGIN = 0.02     # drone kutusundan ve birbirinden pay (goruntu orani)
PLACE_TRIES = 40        # yerlestirme deneme sayisi
HOT = 0.85              # generate_scene ile ayni esik: bunun ustu 3x parlak
ATM_LENGTH = (5000.0, 15000.0)  # atmosfer zayiflama mesafesi (m) — TAHMIN

# weight: secilme agirligi | size: en genis olcu, metre (kus_suru'nda tek kus boyu)
# dist: kameradan uzaklik, metre | min_z: yerden en az yukseklik, metre
# tilt: x / y ekseninde en fazla egim (radyan); z (yon) her zaman 0-360
TYPES = {
    "kus":               {"weight": 0.25, "size": (0.25, 2.0), "dist": (5, 150),     "min_z": 2,   "tilt": (0.5, 0.3)},
    "kus_suru":          {"weight": 0.10, "size": (0.25, 1.5), "dist": (30, 300),    "min_z": 5,   "tilt": (0.2, 0.2)},
    "kucuk_ucak":        {"weight": 0.15, "size": (8, 14),     "dist": (150, 2000),  "min_z": 50,  "tilt": (0.25, 0.15)},
    "yolcu_ucagi":       {"weight": 0.15, "size": (30, 70),    "dist": (1000, 8000), "min_z": 300, "tilt": (0.15, 0.1)},
    "helikopter":        {"weight": 0.15, "size": (9, 18),     "dist": (100, 1500),  "min_z": 30,  "tilt": (0.15, 0.2)},
    "sicak_hava_balonu": {"weight": 0.05, "size": (14, 22),    "dist": (300, 3000),  "min_z": 50,  "tilt": (0.05, 0.05)},
    "parasut":           {"weight": 0.05, "size": (8, 12),     "dist": (50, 800),    "min_z": 20,  "tilt": (0.2, 0.1)},
    "kucuk_nesne":       {"weight": 0.07, "size": (0.2, 1.5),  "dist": (5, 100),     "min_z": 2,   "tilt": (1.5, 1.5)},
    "fuze":              {"weight": 0.03, "size": (3, 10),     "dist": (300, 4000),  "min_z": 30,  "tilt": (0.3, 1.2)},
}


# ---------------------------------------------------------------------------
# Yardimcilar
# ---------------------------------------------------------------------------
def _mat(heat, rng):
    """Gri emission materyali; drone materyalleriyle ayni kural."""
    heat = min(1.0, heat * rng.uniform(0.85, 1.15))   # sensor sapmasi
    mat = bpy.data.materials.new("distractor_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (heat, heat, heat, 1.0)
    em.inputs["Strength"].default_value = 3.0 if heat >= HOT else 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _root(name):
    """Bos (empty) kok obje; parcalar buna baglanir. Olusurken birim donusum."""
    bpy.ops.object.empty_add(location=(0.0, 0.0, 0.0))
    r = bpy.context.object
    r.name = f"distractor_{name}"
    return r


def _part(root, rng, kind, loc, scale, heat, rot=(0.0, 0.0, 0.0)):
    """Tek geometrik parca. scale = yari olculer (kup 2 birim, silindir r=1 boy=2)."""
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1.0, location=loc)
    elif kind == "cyl":       # Z ekseni boyunca
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1.0, depth=2.0, location=loc)
    elif kind == "cone":      # tepe +Z'de
        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=1.0, radius2=0.0, depth=2.0, location=loc)
    else:
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=loc)
    o = bpy.context.object
    o.name = "distractor_part"
    o.scale = scale
    o.rotation_euler = rot
    o.data.materials.append(_mat(heat, rng))
    o.parent = root           # kok bu anda birim donusumde -> dunya konumu korunur
    return o


ALONG_X = (0.0, math.pi / 2, 0.0)     # silindiri/koniyi +X'e cevirir
ALONG_NEG_X = (0.0, -math.pi / 2, 0.0)


def _wing_pair(root, rng, half_span, chord, thick, center_off, dihedral, heat, x=0.0, z=0.0):
    """Govdeye bitisik iki kanat; dihedral > 0 kanatlar yukari, < 0 asagi."""
    for side in (1, -1):
        c = Vector((x, side * center_off * math.cos(dihedral), z + center_off * math.sin(dihedral)))
        _part(root, rng, "cube", c, (chord, half_span, thick), heat, rot=(side * dihedral, 0.0, 0.0))


def _mesh_children(root):
    return [o for o in root.children_recursive if o.type == "MESH"]


def _extent(root):
    bpy.context.view_layer.update()
    xs, ys, zs = [], [], []
    for o in _mesh_children(root):
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            xs.append(w.x); ys.append(w.y); zs.append(w.z)
    if not xs:
        return 0.0
    return max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def _fit(root, size):
    """Kokun en genis olcusunu 'size' metreye olcekler."""
    e = _extent(root)
    if e > 0:
        f = size / e
        root.scale = (f, f, f)


def _delete(root):
    for o in list(root.children_recursive) + [root]:
        bpy.data.objects.remove(o, do_unlink=True)


# ---------------------------------------------------------------------------
# Yapicilar: (rng, size) alir, olceklenmis kok dondurur
# ---------------------------------------------------------------------------
def _bird(rng, size):
    r = _root("kus")
    body = rng.uniform(0.40, 0.60)
    _part(r, rng, "sphere", (0.0, 0.0, 0.0), (0.18, 0.06, 0.06), body)              # govde
    _part(r, rng, "sphere", (0.20, 0.0, 0.015), (0.045, 0.04, 0.04), body * 1.1)     # bas
    _wing_pair(r, rng, half_span=0.25, chord=rng.uniform(0.06, 0.10), thick=0.006,
               center_off=0.27, dihedral=rng.uniform(-0.6, 0.9),                    # kanat cirpma ani
               heat=rng.uniform(0.20, 0.32))                                         # tuy: serin
    _part(r, rng, "cube", (-0.22, 0.0, 0.0), (0.06, 0.05, 0.004), 0.25)              # kuyruk
    _fit(r, size)
    return r


def _flock(rng, size):
    r = _root("kus_suru")
    k = rng.randint(3, 12)
    spread = size * rng.uniform(3.0, 10.0)
    heading = rng.uniform(0.0, 2 * math.pi)
    for _ in range(k):
        b = _bird(rng, size * rng.uniform(0.85, 1.15))
        b.location = (rng.uniform(-spread, spread), rng.uniform(-spread, spread),
                      rng.uniform(-spread * 0.3, spread * 0.3))
        b.rotation_euler = (rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2),
                            heading + rng.uniform(-0.4, 0.4))
        b.parent = r
    return r


def _small_plane(rng, size):
    r = _root("kucuk_ucak")
    engine_on = rng.random() > 0.20                      # %20 planor (motorsuz)
    _part(r, rng, "cyl", (0.0, 0.0, 0.0), (0.055, 0.055, 0.37), 0.32, rot=ALONG_X)    # govde
    _part(r, rng, "cube", (0.05, 0.0, 0.06), (0.08, 0.50, 0.008), 0.22)                # ust kanat
    _part(r, rng, "cube", (-0.35, 0.0, 0.02), (0.05, 0.17, 0.005), 0.22)               # yatay kuyruk
    _part(r, rng, "cube", (-0.34, 0.0, 0.09), (0.06, 0.005, 0.08), 0.22)               # dikey kuyruk
    _part(r, rng, "sphere", (0.38, 0.0, 0.0), (0.06, 0.055, 0.055),
          0.95 if engine_on else 0.30)                                                  # burun motoru
    if engine_on:
        _part(r, rng, "cube", (0.33, 0.0, -0.05), (0.04, 0.02, 0.01), 1.0)             # egzoz
    _fit(r, size)
    return r


def _airliner(rng, size):
    r = _root("yolcu_ucagi")
    _part(r, rng, "cyl", (0.0, 0.0, 0.0), (0.035, 0.035, 0.50), 0.30, rot=ALONG_X)    # govde
    for side in (1, -1):                                                                # ok acili kanat
        _part(r, rng, "cube", (-0.06, side * 0.24, -0.015), (0.07, 0.24, 0.006), 0.20,
              rot=(0.0, 0.0, -side * 0.5))
    ys = (0.17, -0.17) if rng.random() < 0.7 else (0.17, -0.17, 0.32, -0.32)          # 2 veya 4 motor
    for y in ys:
        _part(r, rng, "cyl", (0.04, y, -0.04), (0.022, 0.022, 0.05), 0.95, rot=ALONG_X)        # motor
        _part(r, rng, "cone", (-0.07, y, -0.04), (0.02, 0.02, 0.06), 0.75, rot=ALONG_NEG_X)    # sicak iz
    _part(r, rng, "cube", (-0.46, 0.0, 0.01), (0.05, 0.17, 0.004), 0.20)               # yatay kuyruk
    _part(r, rng, "cube", (-0.45, 0.0, 0.09), (0.07, 0.004, 0.09), 0.20)               # dikey kuyruk
    _fit(r, size)
    return r


def _helicopter(rng, size):
    r = _root("helikopter")
    _part(r, rng, "sphere", (0.0, 0.0, 0.0), (0.22, 0.12, 0.13), 0.35)                 # govde
    _part(r, rng, "cyl", (-0.45, 0.0, 0.04), (0.025, 0.025, 0.30), 0.30, rot=ALONG_X)  # kuyruk kolu
    _part(r, rng, "cube", (-0.75, 0.0, 0.08), (0.04, 0.005, 0.07), 0.25)               # kuyruk dikmesi
    _part(r, rng, "cube", (-0.05, 0.0, 0.14), (0.10, 0.06, 0.04), 0.95)                # motor kaputu
    _part(r, rng, "cyl", (-0.16, 0.0, 0.15), (0.025, 0.025, 0.03), 1.0, rot=ALONG_X)   # egzoz
    n = rng.randint(2, 5)                                                               # pervane palleri
    phase = rng.uniform(0.0, 2 * math.pi)
    for k in range(n):
        t = phase + 2 * math.pi * k / n
        _part(r, rng, "cube", (0.25 * math.cos(t), 0.25 * math.sin(t), 0.20),
              (0.25, 0.018, 0.003), 0.15, rot=(0.0, 0.0, t))
    for y in (0.09, -0.09):                                                              # kizaklar
        _part(r, rng, "cyl", (0.0, y, -0.16), (0.012, 0.012, 0.20), 0.25, rot=ALONG_X)
    _fit(r, size)
    return r


def _hot_air_balloon(rng, size):
    r = _root("sicak_hava_balonu")
    _part(r, rng, "sphere", (0.0, 0.0, 0.30), (0.50, 0.50, 0.60), rng.uniform(0.30, 0.50))  # zarf
    _part(r, rng, "cube", (0.0, 0.0, -0.40), (0.06, 0.06, 0.05), 0.30)                       # sepet
    burner_on = rng.random() < 0.5
    _part(r, rng, "sphere", (0.0, 0.0, -0.32), (0.035, 0.035, 0.035),
          1.0 if burner_on else 0.5)                                                          # bek
    _fit(r, size)
    return r


def _paraglider(rng, size):
    r = _root("parasut")
    heat = rng.uniform(0.15, 0.25)
    for k in range(7):                                                                   # kavisli kanopi
        t = -1.0 + k * (2.0 / 6)
        _part(r, rng, "cube", (0.0, 0.5 * math.sin(t), 0.5 * math.cos(t) - 0.2),
              (0.12, 0.08, 0.01), heat, rot=(-t, 0.0, 0.0))
    _part(r, rng, "sphere", (0.0, 0.0, -0.35), (0.05, 0.05, 0.09), 0.50)                # pilot
    if rng.random() < 0.5:                                                               # paramotor
        _part(r, rng, "cyl", (-0.06, 0.0, -0.35), (0.03, 0.03, 0.03), 0.95, rot=ALONG_X)     # motor
        _part(r, rng, "cyl", (-0.10, 0.0, -0.35), (0.12, 0.12, 0.004), 0.20, rot=ALONG_X)    # kafes
    _fit(r, size)
    return r


def _small_object(rng, size):
    r = _root("kucuk_nesne")
    kind = rng.choice(["parti_balonu", "ucurtma", "poset"])
    heat = rng.uniform(0.10, 0.30)                       # ortam sicakligi: soguk gokyuzunde parlak
    if kind == "parti_balonu":
        _part(r, rng, "sphere", (0.0, 0.0, 0.0), (0.40, 0.40, 0.50), heat)
    elif kind == "ucurtma":
        _part(r, rng, "cube", (0.0, 0.0, 0.0), (0.50, 0.35, 0.01), heat, rot=(0.0, 0.0, math.pi / 4))
        _part(r, rng, "cube", (-0.60, 0.0, 0.0), (0.30, 0.01, 0.005), heat)
    else:
        _part(r, rng, "sphere", (0.0, 0.0, 0.0),
              (rng.uniform(0.3, 0.5), rng.uniform(0.3, 0.5), rng.uniform(0.2, 0.5)), heat)
    _fit(r, size)
    return r


def _missile(rng, size):
    r = _root("fuze")
    _part(r, rng, "cyl", (0.0, 0.0, 0.0), (0.04, 0.04, 0.40), 0.45, rot=ALONG_X)       # govde
    _part(r, rng, "cone", (0.46, 0.0, 0.0), (0.04, 0.04, 0.06), 0.50, rot=ALONG_X)     # burun
    _part(r, rng, "cube", (-0.35, 0.0, 0.0), (0.06, 0.10, 0.004), 0.35)                # kanatcik
    _part(r, rng, "cube", (-0.35, 0.0, 0.0), (0.06, 0.004, 0.10), 0.35)                # kanatcik
    plume = rng.uniform(0.4, 1.2)
    _part(r, rng, "cone", (-0.40 - plume / 2, 0.0, 0.0), (0.05, 0.05, plume / 2), 1.0,
          rot=ALONG_NEG_X)                                                               # egzoz izi
    _fit(r, size)
    return r


BUILDERS = {
    "kus": _bird, "kus_suru": _flock, "kucuk_ucak": _small_plane,
    "yolcu_ucagi": _airliner, "helikopter": _helicopter,
    "sicak_hava_balonu": _hot_air_balloon, "parasut": _paraglider,
    "kucuk_nesne": _small_object, "fuze": _missile,
}


# ---------------------------------------------------------------------------
# Yerlestirme
# ---------------------------------------------------------------------------
def _pick(rng):
    total = sum(s["weight"] for s in TYPES.values())
    x = rng.random() * total
    for t, s in TYPES.items():
        x -= s["weight"]
        if x <= 0:
            return t
    return t


def _ray(cam, scene, u, v):
    """Ekran noktasindan (u soldan, v alttan, 0-1) gecen dunya-uzayi yonu."""
    tr, br, bl, tl = cam.data.view_frame(scene=scene)
    p = bl + (br - bl) * u + (tl - bl) * v
    return (cam.matrix_world.to_3x3() @ p).normalized()


def _project(root, cam, scene):
    """Ekrandaki kutu (x0, y0, x1, y1), 0-1, y asagi. Uygun degilse None."""
    bpy.context.view_layer.update()
    xs, ys = [], []
    for o in _mesh_children(root):
        for c in o.bound_box:
            p = world_to_camera_view(scene, cam, o.matrix_world @ Vector(c))
            if p.z <= 0:
                return None                          # kameranin arkasinda
            xs.append(p.x)
            ys.append(1.0 - p.y)
    if not xs:
        return None
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx0, cx1 = max(0.0, x0), min(1.0, x1)
    cy0, cy1 = max(0.0, y0), min(1.0, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    visible = (cx1 - cx0) * (cy1 - cy0) / max((x1 - x0) * (y1 - y0), 1e-12)
    if visible < MIN_VISIBLE:
        return None
    if max(cx1 - cx0, cy1 - cy0) * RES < MIN_PX:
        return None
    return (cx0, cy0, cx1, cy1)


def _overlaps(a, b, m):
    return not (a[2] < b[0] - m or a[0] > b[2] + m or a[3] < b[1] - m or a[1] > b[3] + m)


def _place(root, t, cam, scene, rng, avoid):
    spec = TYPES[t]
    origin = cam.matrix_world.translation
    tx, ty = spec["tilt"]
    for _ in range(PLACE_TRIES):
        d = rng.uniform(*spec["dist"])
        pos = origin + _ray(cam, scene, rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)) * d
        if pos.z < spec["min_z"]:
            continue
        root.location = pos
        root.rotation_euler = (rng.uniform(-tx, tx), rng.uniform(-ty, ty),
                               rng.uniform(0.0, 2 * math.pi))
        box = _project(root, cam, scene)
        if box is None:
            continue
        if any(_overlaps(box, a, AVOID_MARGIN) for a in avoid):
            continue
        return box, d
    return None, None


def _attenuate(root, d, rng):
    """Uzak nesne hava yuzunden sonuk gorunur (basit ustel zayiflama)."""
    k = math.exp(-d / rng.uniform(*ATM_LENGTH))
    for o in _mesh_children(root):
        for m in o.data.materials:
            for n in m.node_tree.nodes:
                if n.type == "EMISSION":
                    c = n.inputs["Color"].default_value
                    n.inputs["Color"].default_value = (c[0] * k, c[1] * k, c[2] * k, 1.0)


def add_distractors(cam, scene, rng, n_max=3, avoid_box=None, require_one=False):
    """Sahneye 1..n_max celdirici ekler. Donus: [(tur, piksel_boyu), ...]

    avoid_box: drone'un YOLO kutusu (cls, x, y, w, h) — celdirici onu ortmez.
    require_one: negatif sahnelerde en az bir celdirici olsun diye ek deneme.
    """
    avoid = []
    if avoid_box is not None:
        _, x, y, w, h = avoid_box
        avoid.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))

    n = rng.randint(1, max(1, n_max))
    extra = 5 if require_one else 0
    placed, attempts = [], 0
    while len(placed) < n and attempts < n + extra:
        attempts += 1
        t = _pick(rng)
        root = BUILDERS[t](rng, rng.uniform(*TYPES[t]["size"]))
        box, d = _place(root, t, cam, scene, rng, avoid)
        if box is None:
            _delete(root)
            continue
        _attenuate(root, d, rng)
        avoid.append(box)
        placed.append((t, round(max(box[2] - box[0], box[3] - box[1]) * RES, 1)))
    return placed