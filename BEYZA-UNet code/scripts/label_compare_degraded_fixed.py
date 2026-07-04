import os
from PIL import Image, ImageDraw, ImageFont

IN_DIR = "outputs/compare_degraded"
OUT_DIR = "outputs/compare_degraded_labeled"

LABELS = ["Degraded Input", "OpenCV Baseline", "BEYZA-UNet Output"]

HEADER_H = 110
FONT_SIZE = 25

os.makedirs(OUT_DIR, exist_ok=True)

# MONOSPACE font → hizalama sapmaz
def get_font(size):
    for p in [
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

font = get_font(FONT_SIZE)

for fname in sorted(os.listdir(IN_DIR)):
    if not fname.endswith(".png"):
        continue

    img = Image.open(os.path.join(IN_DIR, fname)).convert("RGB")
    W, H = img.size

    out = Image.new("RGB", (W, H + HEADER_H), (0, 0, 0))
    out.paste(img, (0, HEADER_H))
    draw = ImageDraw.Draw(out)

    # PANEL MERKEZLERİ — SABİT
    centers = [
        W * 0.166,   # sol
        W * 0.500,   # orta
        W * 0.833    # sağ
    ]

    for label, cx in zip(LABELS, centers):
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        draw.text(
            (int(cx - tw / 2), int((HEADER_H - th) / 2)),
            label,
            fill="white",
            font=font
        )

    out.save(os.path.join(OUT_DIR, fname))
    print("Saved:", fname)

print("\nDONE ->", OUT_DIR)
