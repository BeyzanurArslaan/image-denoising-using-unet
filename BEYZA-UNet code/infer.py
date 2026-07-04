import os
import glob
import torch
import argparse
import torchvision.transforms as T
from PIL import Image
from model import UNetSmall


def load_image(path, size=256):
    img = Image.open(path).convert("RGB")
    tfm = T.Compose([
        T.Resize((size, size)),
        T.ToTensor()
    ])
    return tfm(img).unsqueeze(0)


def save_image(tensor, path):
    tensor = tensor.squeeze(0).clamp(0, 1).cpu()
    T.ToPILImage()(tensor).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/beyza_image.pth")
    parser.add_argument("--input", default="data/old_photos")
    parser.add_argument("--output", default="outputs/beyza_unet")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output, exist_ok=True)

    model = UNetSmall().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    if os.path.isdir(args.input):
        paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths += glob.glob(os.path.join(args.input, ext))
    else:
        paths = [args.input]

    if not paths:
        raise RuntimeError("No input images found")

    for p in paths:
        x = load_image(p).to(device)
        with torch.no_grad():
            y = model(x)

        name = os.path.splitext(os.path.basename(p))[0]
        out_path = os.path.join(args.output, f"{name}_out.png")
        save_image(y, out_path)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()

