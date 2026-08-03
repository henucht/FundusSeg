import os
import cairosvg
from PIL import Image
import io

svg_path = r"E:\FundusSeg\assets\icon.svg"
out_dir = r"E:\FundusSeg\assets"

sizes = [16, 32, 48, 64, 128, 256]
images = []

for size in sizes:
    png_bytes = cairosvg.svg2png(
        url=svg_path,
        output_width=size,
        output_height=size,
        background_color="white",
    )
    img = Image.open(io.BytesIO(png_bytes))
    # cairosvg already returns RGBA if background is transparent; with white bg it may be RGB.
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    img.save(os.path.join(out_dir, f"icon_{size}.png"), "PNG")
    images.append(img)

# Save multi-size ICO (commonly 16, 32, 48, 256)
ico_images = [img for img in images if img.size[0] in (16, 32, 48, 256)]
# Pillow writes ICO with all provided images; first image should be smallest for legacy apps.
ico_images[0].save(
    os.path.join(out_dir, "icon.ico"),
    format="ICO",
    sizes=[(img.size[0], img.size[1]) for img in ico_images],
    append_images=ico_images[1:],
)

print("Generated icon files in:", out_dir)
for f in sorted(os.listdir(out_dir)):
    if f.startswith("icon"):
        print(" -", f)
