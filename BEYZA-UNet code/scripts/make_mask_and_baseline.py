import os, glob
import cv2
import numpy as np
from tqdm import tqdm

def preprocess(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(gray)
    g = cv2.bilateralFilter(g, 7, 30, 30)
    return g

def scratch_mask(gray):
    g = preprocess(gray)

    # Black-hat highlights thin dark scratches
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)

    # Otsu threshold
    _, th = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Refine mask
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k1, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k1, iterations=1)

    # If mask too aggressive, shrink a bit
    if (th > 0).mean() > 0.08:
        th = cv2.erode(th, k1, iterations=1)

    th = cv2.erode(th, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)  

        # --- keep only thin/small scratch-like components ---
    num, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    filtered = np.zeros_like(th)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        # keep small/thin blobs; remove large structural edges
        if area < 800 and (w <= 15 or h <= 15):
            filtered[labels == i] = 255
    th = filtered
  

    return th

def inpaint_baseline(img_bgr, mask):
    return cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)

def main():
    in_dir = "data/old_photos"
    out_mask = "outputs/masks"
    out_base = "outputs/baseline_opencv"
    os.makedirs(out_mask, exist_ok=True)
    os.makedirs(out_base, exist_ok=True)

    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(in_dir, "**", e), recursive=True)

    if not files:
        print("No images found under data/old_photos")
        return

    for fp in tqdm(files, desc="Processing"):
        img = cv2.imread(fp)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        mask = scratch_mask(gray)
        base = inpaint_baseline(img, mask)

        name = os.path.splitext(os.path.basename(fp))[0]
        cv2.imwrite(os.path.join(out_mask, f"{name}_mask.png"), mask)
        cv2.imwrite(os.path.join(out_base, f"{name}_baseline.png"), base)

    print("Done. Check outputs/masks and outputs/baseline_opencv")

if __name__ == "__main__":
    main()
