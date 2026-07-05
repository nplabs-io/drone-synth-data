"""
generate_scene.py
==================
Blender icinde calisir (blender --background --python generate_scene.py -- --count N)
 
Ne yapar:
1. Bos bir sahne kurar (gokyuzu + zemin + isik)
2. Bir drone modelini rastgele konum/aci/olcekte yerlestirir
3. Kamerayi rastgele bir noktadan drone'a baktirir
4. RGB render alir
5. Drone'un ekrandaki 2D kutusunu hesaplayip YOLO formatinda etiket dosyasi yazar
 
Bu, MVP (hafta 1) versiyonu: tek drone, basit shader, sabit arka plan renk
gradyani. Domain randomization (hafta 2) bir sonraki asamada eklenecek.
"""
 
import bpy
import sys
import random
import math
import os
 
# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
IMG_DIR = os.path.join(OUTPUT_DIR, "images")
LABEL_DIR = os.path.join(OUTPUT_DIR, "labels")
RENDER_RES = (640, 640)  # YOLO icin kare cozunurluk pratik
DRONE_CLASS_ID = 0  # YOLO'da tek sinifimiz var: "drone"
 
 
def get_arg(flag, default):
    """Komut satirindan '-- --count 10' gibi argumanlari okur."""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    if flag in argv:
        idx = argv.index(flag)
        return argv[idx + 1]
    return default
 
 
def clear_scene():
    """Blender'in varsayilan sahnesini (kup, isik, kamera) temizler."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
 
 
def setup_world():
    """Basit gradyan gokyuzu arka plani kurar."""
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        # Acik mavi gokyuzu tonu (RGB, alpha)
        bg.inputs[0].default_value = (0.55, 0.7, 0.9, 1.0)
        bg.inputs[1].default_value = 1.2  # isik siddeti
 
 
def add_sun():
    """Rastgele aciyla gunes isigi ekler (golgeler her seferinde farkli)."""
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 10))
    sun = bpy.context.object
    sun.rotation_euler = (
        random.uniform(0.3, 1.2),
        random.uniform(-0.5, 0.5),
        random.uniform(0, math.pi * 2),
    )
    sun.data.energy = random.uniform(2.5, 5.0)
 
 
def load_or_placeholder_drone():
    """
    Eger models/ klasorunde bir .glb/.fbx model varsa onu yukler.
    Yoksa basit kup+silindirlerden olusan placeholder bir quadcopter
    siluetleri yaratir -- boylece pipeline model indirmeden de test edilebilir.
    """
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    for fname in os.listdir(models_dir) if os.path.isdir(models_dir) else []:
        if fname.lower().endswith(".glb"):
            bpy.ops.import_scene.gltf(filepath=os.path.join(models_dir, fname))
            return bpy.context.selected_objects[0]
        if fname.lower().endswith(".fbx"):
            bpy.ops.import_scene.fbx(filepath=os.path.join(models_dir, fname))
            return bpy.context.selected_objects[0]
 
    # Placeholder: govde (kup) + 4 kol (silindir) -- gercek model gelene kadar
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
    return body
 
 
def randomize_drone_pose(drone):
    """Drone'u sahne icinde rastgele bir konum/aciya yerlestirir."""
    drone.location = (
        random.uniform(-2, 2),
        random.uniform(-2, 2),
        random.uniform(1, 4),
    )
    drone.rotation_euler = (
        random.uniform(0, math.pi * 2),
        random.uniform(0, math.pi * 2),
        random.uniform(0, math.pi * 2),
    )
 
 
def setup_camera(target):
    """Kamerayi rastgele bir noktadan drone'a baktirir."""
    bpy.ops.object.camera_add(location=(
        random.uniform(-6, 6),
        random.uniform(-6, -3),
        random.uniform(1, 5),
    ))
    cam = bpy.context.object
    bpy.context.scene.camera = cam
 
    # Kamerayi drone'a dogru cevir (basit "track to" mantigi)
    direction = target.location - cam.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot_quat.to_euler()
    return cam
 
 
def render_image(index):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = RENDER_RES
    scene.render.filepath = os.path.join(IMG_DIR, f"drone_{index:04d}.png")
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath
 
 
def compute_yolo_bbox(drone, cam, scene):
    """
    Drone'un 3D konumunu kameranin gordugu 2D ekran koordinatina projekte eder
    ve YOLO formatinda (class x_center y_center width height, hepsi 0-1 araliginda)
    bir kutu hesaplar.
 
    Not: Bu basitlestirilmis versiyon, drone'un bounding-box kosesi yerine
    kaba bir yaricap varsayarak kutu genisligi tahmini yapar. Hafta 2'de
    gercek mesh sinirlarindan (bound_box) tam projeksiyona gecilecek.
    """
    from bpy_extras.object_utils import world_to_camera_view
 
    co_2d = world_to_camera_view(scene, cam, drone.matrix_world.translation)
    x, y = co_2d.x, 1 - co_2d.y  # Blender'da Y ekseni ters
 
    # Kaba genislik/yukseklik tahmini (drone kamera'ya uzakligina gore kuculur)
    distance = (drone.location - cam.location).length
    apparent_size = max(0.02, 1.2 / distance)
 
    return DRONE_CLASS_ID, x, y, apparent_size, apparent_size
 
 
def write_label(index, bbox):
    cls, x, y, w, h = bbox
    path = os.path.join(LABEL_DIR, f"drone_{index:04d}.txt")
    with open(path, "w") as f:
        f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
 
 
def main():
    count = int(get_arg("--count", "5"))
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(LABEL_DIR, exist_ok=True)
 
    for i in range(count):
        clear_scene()
        setup_world()
        add_sun()
        drone = load_or_placeholder_drone()
        randomize_drone_pose(drone)
        cam = setup_camera(drone)
 
        render_image(i)
        bbox = compute_yolo_bbox(drone, cam, bpy.context.scene)
        write_label(i, bbox)
 
        print(f"[{i+1}/{count}] render + etiket tamamlandi")
 
    print(f"Bitti. Goruntuler: {IMG_DIR}  Etiketler: {LABEL_DIR}")
 
 
if __name__ == "__main__":
    main()