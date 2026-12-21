"""Copy CLAHE fundus images into dry, wet, and healthy folders.

Images come from data/cfp-clahe-448x448. The filename prefix is the class:
f-d is dry AMD, f-w is wet AMD, and f-h is healthy. PCV (f-p) is left out.
"""

import shutil
from pathlib import Path
import imageio as io

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "data" / "cfp-clahe-448x448"
DATA_DIR = REPO_ROOT / "data" / "mmc"
OUTPUT_DIRS = {
    "d": DATA_DIR / "dry",
    "w": DATA_DIR / "wet",
    "h": DATA_DIR / "healthy",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def class_of(path):
    """'d', 'w', or 'h' from an f-d / f-w / f-h filename, otherwise None."""
    parts = path.stem.split("-")
    if len(parts) >= 2 and parts[0] == "f" and parts[1] in OUTPUT_DIRS:
        return parts[1]
    return None


def split_images(source_dir=SOURCE_DIR, output_dirs=OUTPUT_DIRS):
    source_dir = Path(source_dir)
    for output_dir in output_dirs.values():
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    copied = {label: 0 for label in output_dirs}
    paths = sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for path in paths:
        label = class_of(path)
        if label is None:
            continue
        image = io.imread(path)
        io.imsave(Path(output_dirs[label]) / path.name.replace(".jpg", ".png"), image)
        copied[label] += 1
        print(f"{label} {copied[label]:3d} {path.name}", flush=True)
    return copied


if __name__ == "__main__":
    counts = split_images()
    print(
        f"copied {counts['d']} dry images to {OUTPUT_DIRS['d']}, "
        f"{counts['w']} wet images to {OUTPUT_DIRS['w']}, "
        f"and {counts['h']} healthy images to {OUTPUT_DIRS['h']}"
    )
