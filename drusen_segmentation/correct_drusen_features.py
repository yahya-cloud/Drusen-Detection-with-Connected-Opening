"""Apply the gaussianizing transformations fitted on the MAPLES train set to the MMC features.

Same mapping as dataset_analysis.ipynb with data_type = "predict", without its plots:
components smaller than any training component are dropped, and ``component`` keeps the
row of the uncorrected file. Writes corrected_drusen_features_mmc.csv next to
drusen_features_mmc.csv.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
MMC_DIR = REPO_ROOT / "data" / "mmc"
TRANSFORMS_PATH = REPO_ROOT / "dataset" / "maples" / "gaussian_transforms.joblib"

FITTED_METHODS = ("box-cox", "yeo-johnson", "quantile_normal")


def _logit(x):
    eps = 1e-6
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


UNFITTED_METHODS = {
    "original": lambda x: x,
    "log": np.log,
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "cbrt": np.cbrt,
    "reciprocal": lambda x: 1 / x,
    "square": np.square,
    "arcsine_sqrt": lambda x: np.arcsin(np.sqrt(x)),
    "logit": _logit,
}


def apply_method(step, values):
    method, fitted = step["method"], step["fitted"]
    if method in FITTED_METHODS:
        return fitted.transform(values.reshape(-1, 1)).ravel()
    if method == "reflect_log":
        return np.log(fitted - values)
    return UNFITTED_METHODS[method](values)


def apply_column(step, values):
    # Values outside the training range are clipped to it; box-cox and logit are
    # undefined outside it.
    values = np.clip(values, *step["range"])
    return step["scaler"].transform(apply_method(step, values).reshape(-1, 1)).ravel()


def drop_unseen_sizes(features, column_steps):
    too_small = features["area"] < column_steps["area"]["range"][0]
    print(
        f"dropped {int(too_small.sum())} of {len(features)} components smaller than the smallest training component"
    )
    return features[~too_small].rename_axis("component").reset_index()


def correct(features, column_steps):
    id_columns = [
        c for c in ("image", "component_id", "label", "component") if c in features.columns
    ]
    corrected = features[id_columns].copy()
    for column, step in column_steps.items():
        values = features[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        transformed = np.full(values.shape, np.nan)
        transformed[finite] = apply_column(step, values[finite])
        corrected[column] = transformed
    return corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=MMC_DIR / "drusen_features_mmc.csv")
    parser.add_argument("--transforms", type=Path, default=TRANSFORMS_PATH)
    args = parser.parse_args()

    column_steps = joblib.load(args.transforms)
    features = drop_unseen_sizes(pd.read_csv(args.input), column_steps)
    corrected = correct(features, column_steps)
    output = args.input.with_name(f"corrected_{args.input.name}")
    corrected.to_csv(output, index=False)
    print(f"saved {output}, {len(corrected)} components from {corrected['image'].nunique()} images")


if __name__ == "__main__":
    main()
