from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import re
import math

src = Path("real_data/svanstrom_ir/finetune_pool/images")
out = Path("outputs/banner_candidates")
out.mkdir(parents=True, exist_ok=True)

groups = {}

for p in src.glob("svIR_drone_*.png"):
    m = re.match(r"^(svIR_drone_[^_]+)_f(\d+)\.png$", p.name, re.I)
    if m:
        groups.setdefault(m.group(1), []).append((int(m.group(2)), p))

selected = []
for name, frames in sorted(groups.items()):
    frame_no, path = min(frames, key=lambda x: abs(x[0] - 150))
    selected.append((name, frame_no, path))

cols, tile_w, tile_h, margin = 4, 260, 225, 12

for part in range(math.ceil(len(selected) / 16)):
    chunk = selected[part * 16:(part + 1) * 16]
    rows = math.ceil(len(chunk) / cols)
    sheet = Image.new(
        "RGB",
        (margin * 2 + cols * tile_w, margin * 2 + rows * tile_h),
        "#20252b"
    )
    draw = ImageDraw.Draw(sheet)

    for i, (name, frame_no, path) in enumerate(chunk):
        x = margin + (i % cols) * tile_w
        y = margin + (i // cols) * tile_h

        with Image.open(path) as im:
            thumb = ImageOps.contain(
                im.convert("RGB"), (240, 192),
                method=Image.Resampling.LANCZOS
            )
            sheet.paste(thumb, (x + 8, y + 5))

        draw.text(
            (x + 8, y + 202),
            f"{name}  frame {frame_no:04d}",
            fill="white"
        )

    dest = out / f"drone_candidates_{part + 1:02d}.png"
    sheet.save(dest)
    print(f"Created: {dest}")

print(f"\nToplam kayıt: {len(selected)}")
