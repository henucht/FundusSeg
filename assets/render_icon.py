import os
import io
import cairosvg
from PIL import Image

OUT_DIR = r"E:\FundusSeg\assets"
SIZES = [16, 32, 48, 64, 128, 256]
SVG_PATH = os.path.join(OUT_DIR, "icon.svg")


def main():
    with open(SVG_PATH, "r", encoding="utf-8") as f:
        svg_text = f.read()

    images = []
    for size in SIZES:
        png_bytes = cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            output_width=size,
            output_height=size,
        )
        img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        img.save(os.path.join(OUT_DIR, f"icon_{size}.png"), "PNG")
        images.append(img)
        print(f"  png {size} done")

    ico_sizes = [s for s in SIZES if s in (16, 32, 48, 256)]
    ico_imgs = [next(i for i in images if i.size[0] == s) for s in ico_sizes]
    ico_path = os.path.join(OUT_DIR, "icon.ico")
    ico_imgs[0].save(
        ico_path,
        format="ICO",
        sizes=[(i.size[0], i.size[1]) for i in ico_imgs],
        append_images=ico_imgs[1:],
    )
    print(f"  ico done -> {ico_path}")
    print("all exported")


if __name__ == "__main__":
    main()
