import cv2
import numpy as np
from pathlib import Path

INPUT_DIR = Path("data/raw")
OUT_DIR = Path("outputs/baseline_dip")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def denoise(img):
    # Median + Bilateral (ikisini bir arada kullanmak bazen daha iyi)
    img = cv2.medianBlur(img, 3)
    img = cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=40)
    return img

def enhance_contrast(img):
    # CLAHE (Histogram Equalization'ın daha iyi versiyonu)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def scratch_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Kenar yakala
    edges = cv2.Canny(gray, 50, 150)

    # Morph ile çizikleri kalınlaştır / birleştir
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    m = cv2.dilate(edges, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)

    # mask 0/255 olsun
    mask = (m > 0).astype(np.uint8) * 255
    return mask

def inpaint(img, mask):
    # Telea veya NS: ikisini de denersin, hangisi daha iyi ise onu raporda gösterirsin
    return cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

def process_one(path):
    img = cv2.imread(str(path))
    if img is None:
        return

    x = denoise(img)
    x = enhance_contrast(x)
    mask = scratch_mask(x)
    out = inpaint(x, mask)

    stem = path.stem
    cv2.imwrite(str(OUT_DIR / f"{stem}_01_input.png"), img)
    cv2.imwrite(str(OUT_DIR / f"{stem}_02_mask.png"), mask)
    cv2.imwrite(str(OUT_DIR / f"{stem}_03_dip.png"), out)

def main():
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = [p for p in INPUT_DIR.iterdir() if p.suffix.lower() in exts]
    print("Found:", len(files))
    for p in files:
        process_one(p)
    print("Done. Outputs:", OUT_DIR)

if __name__ == "__main__":
    main()
