"""Save an optic-disc mask for every MMC dry and healthy fundus image."""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage import color, io

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.optic_disc import OpticDiscDetection

# L* at or below this value is the black surround outside the retina.
FOV_THRESHOLD = 10

DATA_DIR = REPO_ROOT / "data" / "mmc"
INPUT_DIRS = (DATA_DIR / "dry", DATA_DIR / "healthy")
OUTPUT_DIR = DATA_DIR / "optic disc"


def field_of_view(rgb):
    """Largest bright region with its holes filled, so dark lesions stay inside."""
    lightness = color.rgb2lab(rgb[..., :3])[..., 0]
    fov = lightness > FOV_THRESHOLD
    labels, count = ndimage.label(fov)
    if count == 0:
        raise ValueError("no retina found above FOV_THRESHOLD")
    sizes = ndimage.sum(fov, labels, range(1, count + 1))
    return ndimage.binary_fill_holes(labels == np.argmax(sizes) + 1)


def optic_disc_mask(image):
    """Boolean disc mask, using the same detector as the MMC notebook."""
    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    rgb = rgb[..., :3]
    fov = field_of_view(rgb)
    return OpticDiscDetection().detect(rgb, fov)


def save_masks(input_dirs=INPUT_DIRS, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    failed = []
    for input_dir in input_dirs:
        paths = sorted(p for p in Path(input_dir).iterdir() if p.suffix.lower() == ".png")
        for path in paths:
            try:
                image = io.imread(path)
                disc = optic_disc_mask(image)
                mask = disc.astype(np.uint8) * 255
                io.imsave(output_dir / f"{path.stem}.png", mask, check_contrast=False)
            except Exception as error:
                failed.append((path.name, error))
                print(f"failed {path.name}: {error}", flush=True)
                continue
            saved += 1
            print(f"{saved:3d} {path.name}", flush=True)
    if failed:
        print(f"{len(failed)} images failed")
    return saved


if __name__ == "__main__":
    count = save_masks()
    print(f"saved {count} masks to {OUTPUT_DIR}")
