# Drusen Detection with Connected Opening

## Setup with Python and Pipenv

This project uses Python 3.11 and Pipenv. The dependency list lives in `Pipfile`, and exact versions are pinned in `Pipfile.lock`.

1. Install Python 3.11.
2. Install Pipenv:

```bash
pip install pipenv
```

3. From the project root, create the virtual environment and install the locked packages:

```bash
pipenv install --python 3.11
```

4. Activate the environment:

```bash
pipenv shell
```

5. Start Jupyter and open a notebook:

```bash
pipenv run jupyter notebook
```

You can also run a script inside the environment without activating it:

```bash
pipenv run python preprocessing/build_preprocessed_fundus.py
```

## How `preprocessing/fov.ipynb` works

`fov.ipynb` is an exploratory notebook for extracting the retinal field of view from a color fundus image and enhancing the green channel inside that field.

The notebook loads one sample image, `./input_images/f-d-27559-l.png`, then builds a binary FOV mask. Pixels whose green channel is above `FOV_THRESHOLD` (50) are treated as retina. Connected components are labeled, the largest component is kept, and holes are filled so dark lesions stay inside the mask.

That mask is then used for CLAHE on the green channel. Pixels outside the retina are filled with the mean green value of the retinal field before CLAHE runs, so the black surround does not dominate the local tiles. After enhancement, pixels outside the mask are set back to zero.

The last cells compare the original image with the CLAHE result, then try a second FOV variant: threshold the red channel at 10 and inspect the mask with and without hole filling.
