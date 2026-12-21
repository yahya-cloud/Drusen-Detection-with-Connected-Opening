"""Segment MMC vessels with fundus_image_toolbox, prune them, and save the masks."""

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import fundus_image_toolbox as fit
import numpy as np
from skimage import io
from skimage.util import img_as_ubyte

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocessing.vessels_pruning import VesselsPruning

DATA_DIR = REPO_ROOT / "data" / "mmc"
INPUT_DIRS = (DATA_DIR / "dry", DATA_DIR / "healthy")
OUTPUT_DIR = DATA_DIR / "vessels"

# Same settings as the MMC notebook.
DEVICE = "cpu"
THRESHOLD = 0.5
MIN_BRANCH_LENGTH = 20
MIN_VESSEL_LENGTH = 80
BATCH_SIZE = 2
N_WORKERS = 6


def image_paths(input_dirs=INPUT_DIRS):
    paths = []
    for input_dir in input_dirs:
        paths.extend(
            sorted(path for path in Path(input_dir).iterdir() if path.suffix.lower() == ".png")
        )
    return paths


def segment_vessels(ensemble, images):
    """Binary vessel masks from the fundus_image_toolbox ensemble."""
    predicted = fit.ensemble_predict_segmentation(ensemble, images, threshold=THRESHOLD)
    if predicted.ndim == 2:
        return [predicted]
    return [predicted[index] for index in range(len(predicted))]


def chunk_paths(paths, n_workers):
    """Split paths into at most n_workers contiguous chunks."""
    n_workers = max(1, min(n_workers, len(paths)))
    chunk_size = (len(paths) + n_workers - 1) // n_workers
    return [paths[start : start + chunk_size] for start in range(0, len(paths), chunk_size)]


def process_chunk(path_strings, output_dir):
    """Segment, prune, and save one chunk. The ensemble is loaded in this worker."""
    output_dir = Path(output_dir)
    ensemble = fit.load_segmentation_ensemble(device=DEVICE)
    saved = []
    failed = []
    paths = [Path(path) for path in path_strings]

    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start : start + BATCH_SIZE]
        images = []
        names = []
        for path in batch_paths:
            image = io.imread(path)
            if image.ndim != 3:
                failed.append((path.name, "not an RGB image"))
                print(f"failed {path.name}: not an RGB image", flush=True)
                continue
            images.append(image[..., :3])
            names.append(path.stem)
        if not images:
            continue

        try:
            vessel_masks = segment_vessels(ensemble, images)
            pruned_vessels =[] 
            VesselsPruning(
                input_array=[np.array(mask, dtype=np.uint8) for mask in vessel_masks],
                names=names,
                output_array=pruned_vessels,
                min_branch_length=MIN_BRANCH_LENGTH,
                min_vessel_length=MIN_VESSEL_LENGTH,
            ).run()
        except Exception as error:
            for name in names:
                failed.append((f"{name}.png", str(error)))
                print(f"failed {name}.png: {error}", flush=True)
            continue

        for name, pruned in zip(names, pruned_vessels):
            io.imsave(
                output_dir / f"{name}.png",
                img_as_ubyte(pruned),
                check_contrast=False,
            )
            saved.append(name)
            print(f"saved {name}.png", flush=True)

    return saved, failed


def save_pruned_vessels(
    input_dirs=INPUT_DIRS,
    output_dir=OUTPUT_DIR,
    n_workers=N_WORKERS,
    limit=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = image_paths(input_dirs)
    if limit is not None:
        paths = paths[:limit]
    chunks = chunk_paths(paths, n_workers)
    print(
        f"Processing {len(paths)} images in {len(chunks)} chunks with {n_workers} workers",
        flush=True,
    )

    saved = 0
    failed = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(process_chunk, [str(path) for path in chunk], str(output_dir))
            for chunk in chunks
        ]
        for future in as_completed(futures):
            try:
                chunk_saved, chunk_failed = future.result()
            except Exception as error:
                failed.append(("chunk", str(error)))
                print(f"failed chunk: {error}", flush=True)
                continue
            saved += len(chunk_saved)
            failed.extend(chunk_failed)

    if failed:
        print(f"{len(failed)} images failed")
    return saved


if __name__ == "__main__":
    count = save_pruned_vessels()
    print(f"saved {count} masks to {OUTPUT_DIR}")
