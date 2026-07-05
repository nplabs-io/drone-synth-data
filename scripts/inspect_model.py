# scripts/inspect_model.py
# calistir: blender --background --python scripts\inspect_model.py
import bpy, os

models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
glb = next(f for f in os.listdir(models_dir) if f.lower().endswith(".glb"))
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=os.path.join(models_dir, glb))

for obj in bpy.data.objects:
    if obj.type == "MESH":
        mats = [m.name for m in obj.data.materials] if obj.data.materials else []
        print(f"MESH: {obj.name:40s} malzemeler: {mats}")