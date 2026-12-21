"""Save drusen-candidate and field-of-view masks for MMC dry and healthy images.

The optic disc center comes from optic_disc.txt, whose lines are
``image.png (x, y)`` with x the column and y the row.
"""

import re
import sys
from pathlib import Path

import numpy as np
from skimage import io
import skimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.illumination_normalization import IlluminationNormalization

DATA_DIR = REPO_ROOT / "data" / "mmc"
INPUT_DIRS = (DATA_DIR / "dry", DATA_DIR / "healthy", DATA_DIR / "wet")
OUTPUT_DIR = DATA_DIR / "drusen_candidates"
FOV_DIR = DATA_DIR / "fov"
OPTIC_DISC_PATH = DATA_DIR / "optic_disc.txt"
COORDINATE_LINE = re.compile(
    r"^(?P<image>.+?)\s*\(\s*(?P<x>-?\d+(?:\.\d+)?)\s*,\s*(?P<y>-?\d+(?:\.\d+)?)\s*\)\s*$"
)


def image_paths(input_dirs=INPUT_DIRS):
    paths = []
    for input_dir in input_dirs:
        paths.extend(
            sorted(
                path
                for path in Path(input_dir).iterdir()
                if path.suffix.lower() == ".png"
            )
        )
    return paths


def read_optic_disc_centers(path=OPTIC_DISC_PATH):
    """Map an image file name to its optic disc center, as (row, col)."""
    centers = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = COORDINATE_LINE.match(line.strip())
        if match is None:
            raise ValueError(f"unexpected line in {path}: {line!r}")
        centers[match["image"]] = np.array(
            [float(match["y"]), float(match["x"])], dtype=float
        )
    return centers


def save_masks(
    input_dirs=INPUT_DIRS,
    output_dir=OUTPUT_DIR,
    fov_dir=FOV_DIR,
    optic_disc_path=OPTIC_DISC_PATH,
    limit=None,
):
    output_dir = Path(output_dir)
    fov_dir = Path(fov_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fov_dir.mkdir(parents=True, exist_ok=True)
    optic_disc = read_optic_disc_centers(optic_disc_path)
    detector = IlluminationNormalization(optic_disc_centers=optic_disc)

    paths = image_paths(input_dirs)
    if limit is not None:
        paths = paths[:limit]

    saved = 0
    failed = []
    for path in paths:
        try:
            image = io.imread(path)
            if image.ndim != 3:
                raise ValueError("not an RGB image")
            disc_center = detector.center_for(path)
            if disc_center is None:
                raise KeyError(f"no optic disc center in {Path(optic_disc_path).name}")
            fov, candidates = detector.detect(image[..., :3], disc_center=disc_center)
            candidates = skimage.morphology.remove_small_objects(candidates, max_size=5, connectivity=2)
            io.imsave(
                output_dir / f"{path.stem}.png",
                candidates.astype(np.uint8) * 255,
                check_contrast=False,
            )
            io.imsave(
                fov_dir / f"{path.stem}.png",
                fov.astype(np.uint8) * 255,
                check_contrast=False,
            )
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
