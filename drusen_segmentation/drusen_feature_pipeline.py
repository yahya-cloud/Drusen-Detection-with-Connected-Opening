import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage import io

DRUSEN_DIR = Path(__file__).resolve().parent
REPO_ROOT = DRUSEN_DIR.parent
for path in (DRUSEN_DIR, REPO_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from drusen_detection.feature_extraction import FeatureExtraction

COORDINATE_LINE = re.compile(
    r"^(?P<image>.+?)\s*\(\s*(?P<x>-?\d+(?:\.\d+)?)\s*,\s*(?P<y>-?\d+(?:\.\d+)?)\s*\)\s*$"
)


def read_coordinates(path):
    """Map image name to (row, col). Lines are ``image (x, y)``, x the column and y the row."""
    coordinates = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = COORDINATE_LINE.match(line.strip())
        if match is None:
            raise ValueError(f"unexpected line in {path}: {line!r}")
        coordinates[match["image"]] = np.array(
            [float(match["y"]), float(match["x"])], dtype=float
        )
    return coordinates


class DrusenFeaturePipelineMMC:
    """Record features of the drusen candidates of the MMC dry and healthy images.

    Everything is read from data/mmc: the original images from the dry and healthy
    folders, the vessel masks from "vessels", the field-of-view masks from "fov",
    and the fovea and optic disc centers from fovea.txt and optic_disc.txt.

    prediction=False reads the labeled masks in "drusen_masks" and
    "non_drusen_masks". prediction=True reads the names in prediction_images.txt
    and their masks in "drusen_candidates", and writes a separate feature table.

    The feature table is written, plus one 16-bit label image per mask in
    component_labels/<label>/<image>. The component_id column, "<label>/<image>/<n>",
    names the component whose pixels equal n in that label image.
    """

    def __init__(
        self,
        data="mmc",
        classes=("dry", "healthy"),
        connectivity=8,
        contrast_kernel_radius=6,
        n_workers=None,
        prediction=False,
    ):
        self.data = data
        self.classes = classes
        self.connectivity = connectivity
        self.contrast_kernel_radius = contrast_kernel_radius
        self.n_workers = n_workers
        self.prediction = prediction

        self.data_dir = REPO_ROOT / "data" / data
        self.equalized_green_dir = self.data_dir / "equalized_green"

        if prediction:
            prediction_images = [
                line.strip()
                for line in (self.data_dir / "prediction_images.txt")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.candidates_mask_paths = [
                self.data_dir / "drusen_candidates" / image_name
                for image_name in prediction_images
            ]
        else:
            self.candidates_mask_paths = list(
                (self.data_dir / "drusen_masks").glob("*.png")
            ) + list((self.data_dir / "non_drusen_masks").glob("*.png"))

        self.fovea = read_coordinates(self.data_dir / "fovea.txt")
        self.optic_disc = read_coordinates(self.data_dir / "optic_disc.txt")
        self.vessels_dir = self.data_dir / "vessels"
        self.fov_dir = self.data_dir / "fov"
        self.output_dir = self.data_dir
        self.component_labels_dir = self.data_dir / "component_labels"
        features_name = (
            f"drusen_features_prediction_{data}.csv"
            if prediction
            else f"drusen_features_{data}.csv"
        )
        self.features_path = self.output_dir / features_name

    def mmc_landmarks(self, image_name):
        """Fovea and optic disc centers, plus vessel and retinal-boundary distances."""
        vessels = io.imread(self.vessels_dir / image_name) > 0
        fov = io.imread(self.fov_dir / image_name) > 0
        if fov.ndim == 3:
            fov = fov[..., 0]
        if fov.shape != vessels.shape:
            raise ValueError(
                f"{image_name}: fov shape {fov.shape} does not match vessels {vessels.shape}"
            )
        return {
            "fovea": self.fovea[image_name],
            "optic_disc": self.optic_disc[image_name],
            "vessel_distance": cv2.distanceTransform(
                (~vessels).astype(np.uint8), cv2.DIST_L2, 5
            ),
            "boundary_distance": cv2.distanceTransform(
                fov.astype(np.uint8), cv2.DIST_L2, 5
            ),
        }

    def _record_features(
        self, mask_image, original_image, label, image_name, landmarks
    ):
        extractor = FeatureExtraction(
            mask_image=mask_image,
            original_image=original_image,
            connectivity=self.connectivity,
            contrast_kernel_radius=self.contrast_kernel_radius,
            landmarks=landmarks,
        )
        extractor.run()
        labels_path = self.component_labels_dir / label / image_name
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        io.imsave(labels_path, extractor.component_labels, check_contrast=False)

        table = extractor.components.copy()
        table.insert(0, "image", image_name)
        table.insert(
            1,
            "component_id",
            [f"{label}/{image_name}/{n}" for n in range(1, len(table) + 1)],
        )
        table["label"] = label
        return table

    def _process_mmc_chunk(self, chunk):
        frames = []
        for candidate_mask, label in chunk:
            image_name = candidate_mask.name
            try:
                image = io.imread(self.equalized_green_dir / image_name)
                green = image[..., 1] if image.ndim == 3 else image
                candidates = (io.imread(candidate_mask) > 0).astype(np.uint8)

                landmarks = self.mmc_landmarks(image_name)
                frames.append(
                    self._record_features(
                        candidates, green, label, image_name, landmarks
                    )
                )
            except Exception as error:
                print(f"failed {image_name}: {error}", flush=True)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def selected_images(self):
        selected = []
        count = 0
        for candidate_mask in self.candidates_mask_paths:
            image_name = candidate_mask.name
            label = "non_drusen" if candidate_mask.parent.name == "non_drusen_masks" else "drusen"

            if  candidate_mask.parent.name == "drusen_masks":
                label = "drusen"
            
            if candidate_mask.parent.name == "non_drusen_masks":
                label = "non_drusen"
            
            if candidate_mask.parent.name == "drusen_candidates":
                label = "nan"


            missing = [
                name
                for name, present in (
                    ("image", (self.equalized_green_dir / image_name).is_file()),
                    ("mask", candidate_mask.is_file()),
                    ("vessels", (self.vessels_dir / image_name).is_file()),
                    ("fov", (self.fov_dir / image_name).is_file()),
                    ("fovea", image_name in self.fovea),
                    ("optic disc", image_name in self.optic_disc),
                )
                if not present
            ]
            if missing:
                print(f"skipped {candidate_mask.name}: missing {', '.join(missing)}")
                continue
            selected.append((candidate_mask, label))
            count += 1

        if self.prediction:
            print(f"{count} prediction images selected")
        else:
            drusen_count = sum(1 for s in selected if s[1] == "drusen")
            non_drusen_count = sum(1 for s in selected if s[1] == "non_drusen")
            print(
                f"{count} images selected: {drusen_count} drusen and {non_drusen_count} non-drusen"
            )
        return selected

    def process_mmc_images(self):
        print("Processing MMC data")

        selected = self.selected_images()
        if not selected:
            return pd.DataFrame()

        n_workers = self.n_workers or os.cpu_count() or 1
        chunk_size = -(-len(selected) // n_workers)
        chunks = [
            selected[i : i + chunk_size] for i in range(0, len(selected), chunk_size)
        ]

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            frames = list(executor.map(self._process_mmc_chunk, chunks))

        return pd.concat(frames, ignore_index=True)

    def process_mmc_images_single_core(self):
        selected = self.selected_images()
        self.features = self._process_mmc_chunk(selected)
        self.features.to_csv(self.features_path, index=False)

    def run(self):
        self.features = self.process_mmc_images()
        self.features.to_csv(self.features_path, index=False)


if __name__ == "__main__":
    pipeline = DrusenFeaturePipelineMMC(n_workers=8, prediction=True)
    pipeline.run()
