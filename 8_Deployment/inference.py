from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import model_def

model = getattr(model_def, model_def.BEST_MODEL_CLASS)()
model.load_state_dict(
    torch.load(Path(__file__).parent / "model.pth", map_location="cpu")
)
model.eval()  # wajib: ada BatchNorm dan Dropout


def preprocess(img):
    """Ubah gambar bebas menjadi format Fashion-MNIST: 28x28, grayscale, background hitam."""
    # Background transparan dijadikan putih, lalu grayscale
    img = img.convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    img = Image.alpha_composite(white, img).convert("L")

    # Fashion-MNIST: objek terang di background hitam
    a = np.array(img)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) > 127:
        img = ImageOps.invert(img)

    # Crop ke objek, lalu resize + padding ke 28x28
    bbox = img.point(lambda p: 255 if p > 30 else 0).getbbox()
    if bbox:
        img = img.crop(bbox)
    return ImageOps.pad(img, (28, 28), color=0)


def predict(img):
    """Kembalikan (dict probabilitas per kelas, gambar 28x28 yang dilihat model)."""
    img = preprocess(img)
    x = torch.from_numpy(np.array(img, dtype="float32") / 255.0)[None, None]
    with torch.no_grad():
        probs = torch.softmax(model(x)[0], dim=0)
    return dict(zip(model_def.CLASS_NAMES, probs.tolist())), img
