import os
from PIL import Image

DEG_DIR  = "data/old_photos_degraded"
CV_DIR   = "outputs/baseline_opencv"
UNET_DIR = "outputs/beyza_unet_degraded"
OUT_DIR  = "outputs/compare_degraded"

os.makedirs(OUT_DIR, exist_ok=True)

def load256(p):
    return Image.open(p).convert("RGB").resize((256, 256))

def find_cv(base):
    if base.endswith("_degraded"):
        orig = base.replace("_degraded", "")
    else:
        orig = base
    return os.path.join(CV_DIR, f"{orig}_baseline.png")

for f in sorted(os.listdir(DEG_DIR)):
    if not f.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    base = os.path.splitext(f)[0]
    deg_path = os.path.join(DEG_DIR, f)
    cv_path = find_cv(base)
    unet_path = os.path.join(UNET_DIR, f"{base}_out.png")

    if not os.path.exists(cv_path) or not os.path.exists(unet_path):
        print(f"Skipping {base}")
        continue

    img_deg  = load256(deg_path)
    img_cv   = load256(cv_path)
    img_unet = load256(unet_path)

    w, h = img_deg.size
    canvas = Image.new("RGB", (w*3, h))
    canvas.paste(img_deg,  (0,0))
    canvas.paste(img_cv,   (w,0))
    canvas.paste(img_unet, (w*2,0))

    out_path = os.path.join(OUT_DIR, f"{base}_compare.png")
    canvas.save(out_path)
    print("Saved:", out_path)

print("\nDone ->", OUT_DIR)

