import cv2
import numpy as np
from pathlib import Path

IN_DIR = Path("outputs/baseline_dip")
OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Kaç örnek gösterelim
N = 6  # 6 foto = rapor için ideal

def read(path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Cannot read: {path}")
    return img

def resize_to(img, size):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

def main():
    inputs = sorted(IN_DIR.glob("*_01_input.png"))[:N]
    dips   = [Path(str(p).replace("_01_input.png", "_03_dip.png")) for p in inputs]

    imgs_in = [read(p) for p in inputs]
    imgs_dp = [read(p) for p in dips]

    # Hepsini aynı boyuta getir
    h, w = 320, 320
    imgs_in = [resize_to(im, (w,h)) for im in imgs_in]
    imgs_dp = [resize_to(im, (w,h)) for im in imgs_dp]

    row1 = np.concatenate(imgs_in, axis=1)
    row2 = np.concatenate(imgs_dp, axis=1)
    grid = np.concatenate([row1, row2], axis=0)

    cv2.imwrite(str(OUT / "dip_before_after_grid.png"), grid)
    print("Saved:", OUT / "dip_before_after_grid.png")

if __name__ == "__main__":
    main()
