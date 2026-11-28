from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
src = sorted(Path("outputs/images").glob("drone_*.png"))[:48]
out = Path("outputs/banner_candidates"); out.mkdir(parents=True, exist_ok=True)
cols, tw, th = 6, 210, 190
sheet = Image.new("RGB", (cols*tw+16, ((len(src)+cols-1)//cols)*th+16), "#20252b")
d = ImageDraw.Draw(sheet)
for i, p in enumerate(src):
    x, y = 8 + (i % cols)*tw, 8 + (i // cols)*th
    with Image.open(p) as im:
        sheet.paste(ImageOps.contain(im.convert("RGB"), (200, 165)), (x, y))
    d.text((x, y+168), p.name, fill="white")
sheet.save(out / "render_candidates_01.png")
print("Created:", out / "render_candidates_01.png", "| files:", len(src))
