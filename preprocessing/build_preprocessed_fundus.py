"""Preprocess MMC-AMD color fundus images and save dry and healthy sets.

Images come from data/cfp-448x448. The filename prefix is the class:
f-d is dry AMD and f-h is healthy. Wet AMD (f-w) and PCV (f-p) are left out.

Only the green channel is mean-centered inside the retinal field and then
CLAHE-enhanced. That channel is saved as a grayscale PNG. The correction is
the one used in maples/maples_dr.ipynb.
"""

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage import io

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "data" / "cfp-448x448"
DATA_DIR = REPO_ROOT / "data" / "mmc"
OUTPUT_DIRS = {
    "d": DATA_DIR / "equalized_green",
    "h": DATA_DIR / "equalized_green",
}

# Red at or below this value is the black surround outside the retina. L* is not
# used because the retina of dark images falls below any L* cut that excludes the
# surround, while red stays bright inside the retina even in those images.
FOV_THRESHOLD = 20
CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (16, 16)


def field_of_view(rgb):
    """Largest bright region with its holes filled, so dark lesions stay inside."""
    fov = rgb[..., 0] > FOV_THRESHOLD
    labels, count = ndimage.label(fov)
    if count == 0:
        raise ValueError("no retina found above FOV_THRESHOLD")
    sizes = ndimage.sum(fov, labels, range(1, count + 1))
    return ndimage.binary_fill_holes(labels == np.argmax(sizes) + 1)


def retinal_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask.any(axis=2)
    return mask > 0


def correct_g_channel(green_channel, mask):
    """Mean-center and scale the green channel using only pixels inside the mask."""
    green = np.asarray(green_channel, dtype=np.float32)
    inside = retinal_mask(mask)

    corrected = np.zeros(green.shape[:2], dtype=np.uint8)
    if not np.any(inside):
        return corrected

    values = green[inside]
    centered = values - values.mean()
    span = float(centered.max() - centered.min())
    normalized = (centered - centered.min()) / (span + 1e-8) * 255.0
    corrected[inside] = np.clip(normalized, 0, 255).astype(np.uint8)
    return corrected


def apply_clahe(green_channel, mask, clip_limit=CLIP_LIMIT, tile_grid_size=TILE_GRID_SIZE):
    """Run CLAHE on the retinal field and leave the black surround at zero."""
    green = np.asarray(green_channel, dtype=np.uint8)
    inside = retinal_mask(mask)

    enhanced = np.zeros(green.shape[:2], dtype=np.uint8)
    if not np.any(inside):
        return enhanced

    # Border tiles would otherwise be dominated by the black background.
    filled = green.copy()
    filled[~inside] = np.uint8(np.mean(green[inside]))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    clahe_img = clahe.apply(filled)
    enhanced[inside] = clahe_img[inside]
    return enhanced


def class_of(path):
    """'d' or 'h' from an f-d / f-h filename, otherwise None."""
    parts = path.stem.split("-")
    if len(parts) >= 2 and parts[0] == "f" and parts[1] in OUTPUT_DIRS:
        return parts[1]
    return None


def preprocess(image):
    """CLAHE-enhance the green channel and stack it with the original red and blue."""
    rgb = np.asarray(image)
    if rgb.ndim != 3:
        raise ValueError("not an RGB image")
    rgb = rgb[..., :3].copy()
    mask = field_of_view(rgb)
    green = apply_clahe(correct_g_channel(rgb[:, :, 1], mask), mask)
    rgb[:, :, 1] = green
    return rgb


def save_preprocessed(source_dir=SOURCE_DIR, output_dirs=OUTPUT_DIRS):
    source_dir = Path(source_dir)
    for output_dir in output_dirs.values():
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    saved = {label: 0 for label in output_dirs}
    failed = []
    paths = sorted(path for path in source_dir.iterdir() if path.suffix.lower() == ".jpg")
    for path in paths:
        label = class_of(path)
        if label is None:
            continue
        try:
            enhanced = preprocess(io.imread(path))[:, :, 1]
            io.imsave(
                Path(output_dirs[label]) / f"{path.stem}.png",
                enhanced,
                check_contrast=False,
            )
        except Exception as error:
            failed.append((path.name, error))
            print(f"failed {path.name}: {error}", flush=True)
            continue
        saved[label] += 1
        print(f"{label} {saved[label]:3d} {path.name}", flush=True)

    if failed:
        print(f"{len(failed)} images failed")
    return saved


if __name__ == "__main__":
    counts = save_preprocessed()
    print(
        f"saved {counts['d']} dry images to {OUTPUT_DIRS['d']} "
        f"and {counts['h']} healthy images to {OUTPUT_DIRS['h']}"
    )
