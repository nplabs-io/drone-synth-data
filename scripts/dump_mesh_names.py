"""
dump_mesh_names.py
==================
models/ klasorundeki TUM .glb dosyalarini tek tek yukler ve icindeki
mesh isimlerini listeler. THERMAL_MAP'e eklenecek anahtarlari bulmak icin.

Kullanim:
    blender --background --python scripts/dump_mesh_names.py
"""

import bpy
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE, "models")


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def main():
    files = sorted(f for f in os.listdir(MODELS_DIR) if f.lower().endswith(".glb"))
    if not files:
        print(f"GLB bulunamadi: {MODELS_DIR}")
        return

    for fname in files:
        clear_scene()
        bpy.ops.import_scene.gltf(filepath=os.path.join(MODELS_DIR, fname))
        print("\n" + "=" * 60)
        print(f"MODEL: {fname}")
        print("=" * 60)
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                mats = ", ".join(m.name for m in obj.data.materials if m) or "-"
                print(f"  mesh: {obj.name:<30} materyal: {mats}")

    print("\nBitti. Yukaridaki isimlerden THERMAL_MAP anahtarlarini cikaracagiz.")


if __name__ == "__main__":
    main()