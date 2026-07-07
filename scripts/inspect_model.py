"""Yeni modelin mesh/materyal isimlerini listeler (THERMAL_MAP icin)."""
import bpy

MODEL = r"D:\Program Files(19)\drone-synth-data\models\dji_fpv_combo.glb"  # dosya adini kendi indirdiginle degistir

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=MODEL)

print("\n" + "=" * 50)
for o in bpy.context.scene.objects:
    if o.type == "MESH":
        mats = [m.name for m in o.data.materials if m]
        print(f"MESH: {o.name:30s} materyaller: {mats}")
print("=" * 50)