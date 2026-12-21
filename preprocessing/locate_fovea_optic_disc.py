"""Locate the fovea and optic disc with fundus_image_toolbox and save the coordinates.

Each line of each text file is:

    image (x, y)

x is the column and y is the row, in pixels of the original image.
Fovea coordinates go to fovea.txt and optic-disc coordinates go to optic_disc.txt.
"""

from pathlib import Path

import fundus_image_toolbox as fit
from skimage import io

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "mmc"
INPUT_DIRS = (DATA_DIR / "dry", DATA_DIR / "healthy", DATA_DIR / "wet")
FOVEA_PATH = DATA_DIR / "fovea.txt"
OPTIC_DISC_PATH = DATA_DIR / "optic_disc.txt"

DEVICE = "cpu"
BATCH_SIZE = 8
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_paths(input_dirs=INPUT_DIRS):
    paths = []
    for input_dir in input_dirs:
        paths.extend(
            sorted(
                path
                for path in Path(input_dir).iterdir()
                if path.suffix.lower() in IMAGE_SUFFIXES
            )
        )
    return paths


def format_line(name, x, y):
    """image (x, y), rounded to whole pixels."""
    return f"{name} ({int(round(float(x)))}, {int(round(float(y)))})"


def coordinate_rows(predicted, count):
    """predict() returns one row for a single image and a list for a batch."""
    if count == 1:
        return [predicted]
    return list(predicted)


def locate_batch(model, batch):
    images = [image for _, image in batch]
    predicted = model.predict(images)
    return coordinate_rows(predicted, len(batch))


def save_coordinates(
    input_dirs=INPUT_DIRS,
    fovea_path=FOVEA_PATH,
    optic_disc_path=OPTIC_DISC_PATH,
    batch_size=BATCH_SIZE,
    limit=None,
):
    fovea_path = Path(fovea_path)
    optic_disc_path = Path(optic_disc_path)
    fovea_path.parent.mkdir(parents=True, exist_ok=True)
    optic_disc_path.parent.mkdir(parents=True, exist_ok=True)
    paths = image_paths(input_dirs)
    if limit is not None:
        paths = paths[:limit]

    model, _ = fit.load_fovea_od_model(
        checkpoint_dir="default",
        device=DEVICE,
        return_test_dataloader=False,
    )

    saved = 0
    failed = []
    pending = {}

    def flush(shape, fovea_handle, optic_disc_handle):
        nonlocal saved
        batch = pending.pop(shape, [])
        if not batch:
            return
        try:
            rows = locate_batch(model, batch)
        except Exception as error:
            for path, _ in batch:
                failed.append((path.name, error))
                print(f"failed {path.name}: {error}", flush=True)
            return
        for (path, _), coordinates in zip(batch, rows):
            fovea_x, fovea_y, od_x, od_y = coordinates
            fovea_line = format_line(path.name, fovea_x, fovea_y)
            optic_disc_line = format_line(path.name, od_x, od_y)
            fovea_handle.write(fovea_line + "\n")
            optic_disc_handle.write(optic_disc_line + "\n")
            fovea_handle.flush()
            optic_disc_handle.flush()
            saved += 1
            print(f"{saved:3d} {path.name}", flush=True)

    with (
        fovea_path.open("w", encoding="utf-8") as fovea_handle,
        optic_disc_path.open("w", encoding="utf-8") as optic_disc_handle,
    ):
        for path in paths:
            try:
                image = io.imread(path)
                if image.ndim != 3:
                    raise ValueError("not an RGB image")
                image = image[..., :3]
            except Exception as error:
                failed.append((path.name, error))
                print(f"failed {path.name}: {error}", flush=True)
                continue

            shape = image.shape[:2]
            pending.setdefault(shape, []).append((path, image))
            if len(pending[shape]) >= batch_size:
                flush(shape, fovea_handle, optic_disc_handle)

        for shape in list(pending):
            flush(shape, fovea_handle, optic_disc_handle)

    if failed:
        print(f"{len(failed)} images failed")
    return saved


if __name__ == "__main__":
    count = save_coordinates()
    print(f"saved {count} lines to {FOVEA_PATH} and {OPTIC_DISC_PATH}")
