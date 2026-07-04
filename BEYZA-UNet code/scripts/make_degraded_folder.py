import os
import glob
import cv2
import numpy as np

IN_DIR = "data/old_photos"
OUT_DIR = "data/old_photos_degraded"

# Bozulma şiddeti (istersen değiştir)
NOISE_SIGMA = 25          # 15-40 arası deneyebilirsin
BLUR_K = 5               # 5,7,9,11...
JPEG_QUALITY = 60         # 20-60 arası (düşük => daha bozuk)

os.makedirs(OUT_DIR, exist_ok=True)

paths = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
    paths += glob.glob(os.path.join(IN_DIR, ext))
paths = sorted(paths)

if not paths:
    raise RuntimeError(f"No images found in {IN_DIR}")

def degrade(img_bgr):
    # 1) Blur
    if BLUR_K and BLUR_K > 1:
        img_bgr = cv2.GaussianBlur(img_bgr, (BLUR_K, BLUR_K), 0)

    # 2) Noise
    noise = np.random.normal(0, NOISE_SIGMA, img_bgr.shape).astype(np.float32)
    noisy = img_bgr.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    # 3) JPEG artifact (encode/decode)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]
    ok, enc = cv2.imencode(".jpg", noisy, encode_param)
    if ok:
        noisy = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return noisy

count = 0
for p in paths:
    img = cv2.imread(p, cv2.IMREAD_COLOR)
    if img is None:
        print("Skipping unreadable:", p)
        continue

    out = degrade(img)

    base = os.path.splitext(os.path.basename(p))[0]
    out_path = os.path.join(OUT_DIR, f"{base}_degraded.jpg")
    cv2.imwrite(out_path, out)
    count += 1
    print("Saved:", out_path)

print(f"\nDone. Degraded {count} images -> {OUT_DIR}")
